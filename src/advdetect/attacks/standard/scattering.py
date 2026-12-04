"""ASCM image-domain attack adapted from scenarri/SMGAA (Apache-2.0).

Upstream: c8c5d2cad63b2a79a88becfc4030558e48fb47c2, utils.py/SMGAA.py.
This models added scatterer magnitudes; it is not a measured-echo or outdoor
experiment. Native 128px rendering and the author's 88px crop are explicit.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.signal.windows import taylor
from torch import nn
from torch.nn import functional as F


PARAMETER_NAMES = ('A', 'x', 'y', 'alpha', 'gamma', 'L', 'phi')
LOW = (.001, 20., 20., -1.5, 0., 0., -1.)
HIGH = (10., 107., 107., 1.5, 2., 5., 1.)
STEP = (.05, .5, .5, 0., .01, .025, .01)
TYPES = np.array([[0, 0, 0, a, 0, 0, 0] for a in (1, 1, .5, .5, 0, 0, -.5, -1)])


class ASCMRenderer(nn.Module):
    """Differentiable author-compatible 85x85 frequency response -> 128x128."""
    def __init__(self):
        super().__init__()
        self.fc, self.bandwidth, self.c = 9.6e9, .591e9, 3e8
        self.faim = 2 * math.asin(.25 * self.c / (self.fc * .3047))
        self.px = (.5 * self.c / self.bandwidth) * (84 / 127)
        self.py = .3047 * (84 / 127)
        # Match the author's mixed precision, including float32 FAIM and Fyn.
        fx = np.tile(np.linspace(self.fc-self.bandwidth/2, self.fc+self.bandwidth/2, 85), (85, 1)).T / self.fc
        fa = torch.tensor(self.faim, dtype=torch.float32)
        fy = torch.linspace(-self.fc * torch.sin(fa/2), self.fc * torch.sin(fa/2), 85) / self.fc
        wx = taylor(85, sll=35, norm=False)
        self.register_buffer('fx', torch.from_numpy(fx))
        self.register_buffer('fy', fy.expand(85, 85).clone())
        self.register_buffer('fa', fa)
        self.register_buffer('window', torch.tensor(wx[:, None] * wx[None, :], dtype=torch.float32))
        self.register_buffer('low', torch.tensor(LOW, dtype=torch.float32))
        self.register_buffer('high', torch.tensor(HIGH, dtype=torch.float32))

    def forward(self, theta):
        if theta.ndim != 3 or theta.shape[-1] != 7:
            raise ValueError('ASCM theta must be [population, scatterers, 7]')
        if theta.device != self.fx.device:
            raise ValueError('Move ASCMRenderer to the theta device')
        response = torch.zeros((len(theta), 85, 85), dtype=torch.complex64, device=theta.device)
        radial = torch.sqrt(self.fx.square() + self.fy.square())
        j = torch.complex(theta.new_tensor(0.), theta.new_tensor(1.))
        for scatterer in range(theta.shape[1]):
            a, x, y, alpha, gamma, length, phi = [theta[:, scatterer, k, None, None] for k in range(7)]
            e1 = a * (j * radial) ** alpha
            e2 = torch.exp((-j * 4 * math.pi * self.fc / self.c) * (self.px*x*self.fx + self.py*y*self.fy))
            e3 = torch.sinc(.5 * math.pi * radial / torch.sin(self.fa/2) * length * (84/127)
                            * torch.sin(torch.atan(self.fy/self.fx) - phi*self.faim/2))
            e4 = torch.exp(-gamma*self.fy)
            response = response + (e1*e2*e3*e4).to(torch.complex64)
        return torch.fft.ifft2(F.pad(response[:, None] * self.window, (21, 22, 21, 22))).abs()

    def constrain(self, theta, cpu_generator, suppression=1.):
        """Author's per-scatterer peak scaling, wrapping and box constraints."""
        theta = theta.detach().clone()
        with torch.no_grad():
            peaks = torch.stack([self(theta[:, k:k+1]).flatten(1).max(1).values for k in range(theta.shape[1])], 1)
            # Batch-order nonzero indices preserve the author's random stream,
            # without three GPU->CPU synchronizations for every scatterer.
            for b, k in torch.nonzero(peaks > suppression).cpu().tolist():
                scale = peaks[b, k] + torch.rand(1, generator=cpu_generator).to(theta.device).squeeze()
                theta[b, k, 0] /= scale
            positions = theta[:, :, 1:3]
            theta[:, :, 1:3] = torch.fmod(torch.where(positions > 0, positions, positions+127), 107)
            return theta.clamp(self.low, self.high).requires_grad_(True)


def initialize_theta(scatterers, population, mask, seed, device):
    """Preserve upstream RNG order; mask is an explicit 88x88 coordinate pool."""
    if tuple(mask.shape) != (88, 88):
        raise ValueError('SMGAA coordinate pool must be 88x88')
    coords = torch.nonzero(mask).cpu().numpy()
    if not len(coords):
        raise ValueError('Empty SMGAA initialization coordinate pool')
    rng = np.random.RandomState(seed)
    theta, types, adjustment = np.zeros((population, scatterers, 7)), np.zeros((population, scatterers), int), np.zeros((population, scatterers, 7))
    low, high = np.array(LOW), np.array(HIGH)
    for b in range(population):
        for k in range(scatterers):
            idx = int(rng.randint(8)); types[b, k] = idx
            adjustment[b, k] = [1, 1, 1, 0, 1, 0, 0] if idx in (1, 3, 4, 7) else [1, 1, 1, 0, 0, 1, 1]
            initial = np.zeros(7)
            for column in range(7):
                if column not in (1, 2):
                    initial[column] = rng.rand() * (high[column]-low[column]) + low[column]
                initial[[1, 2]] = coords[rng.randint(len(coords))] + [21, 21]
            theta[b, k] = np.clip(TYPES[idx] + adjustment[b, k]*initial, low, high)
    return (torch.tensor(theta, dtype=torch.float32, device=device),
            torch.tensor(adjustment, dtype=torch.float32, device=device), types)


def select_author_candidate(logits, label):
    probs = logits.softmax(1)
    wrong = logits.argmax(1) != label
    if wrong.any():
        return int(probs.max(1).values.masked_fill(~wrong, -1).argmax())
    return int(probs[:, label].argmin())


def smgaa_one(model, image, label, config, *, seed, mask=None, renderer=None, objective=None):
    """Return one attack + generation parameters. No detector gradients dropped.

    objective(logits, adversarial_images, labels) may replace per-image CE for
    future complete-defense attacks. It must return one objective per candidate.
    The current experiment uses CE only; no adaptive-defense claim is implied.
    """
    if image.shape != (1, 1, 128, 128) and image.shape != (1, 1, 88, 88):
        raise ValueError('SMGAA supports single-channel 88px or 128px model inputs')
    if model.training:
        raise ValueError('Attack victim must be in eval mode')
    size = int(config['render_crop_size'])
    if image.shape[-1] != size or size not in (88, 128):
        raise ValueError('Explicit render crop size must match the model input')
    population, steps, scatterers = map(int, [config['population'], config['steps'], config['scatterers']])
    microbatch = int(config['microbatch'])
    if min(population, steps, scatterers, microbatch) < 1:
        raise ValueError('SMGAA search sizes must be positive')
    renderer = renderer or ASCMRenderer().to(image.device)
    pool = torch.ones(88, 88, dtype=torch.bool) if mask is None else mask
    theta, adjustable, types = initialize_theta(scatterers, population, pool, seed, image.device)
    cpu_rng = torch.Generator().manual_seed(seed)
    device_rng = torch.Generator(device=image.device).manual_seed(seed)
    # GPU random dtheta and CPU random acceptance match the upstream streams.
    step_size = image.new_tensor(STEP).expand(population, scatterers, -1).clone()*adjustable
    with torch.no_grad():
        initial_confidence = model(image).softmax(1)[0, label]
    last_confidence = initial_confidence.expand(population).clone()
    last_theta = theta.clone()
    final = None
    for iteration in range(steps):
        theta = renderer.constrain(theta, cpu_rng, float(config['suppression']))
        logits_parts, gradient_parts = [], []
        for start in range(0, population, microbatch):
            part = theta[start:start+microbatch].detach().requires_grad_(True)
            delta = renderer(part)
            if size == 88:
                delta = delta[:, :, 20:108, 20:108]
            adv = (image + delta).clamp(0, 1)
            logits = model(adv)
            logits_parts.append(logits.detach())
            labels = torch.full((len(part),), label, device=image.device, dtype=torch.long)
            loss = F.cross_entropy(logits, labels, reduction='none') if objective is None else objective(logits, adv, labels)
            gradient_parts.append(torch.autograd.grad(loss.sum()/population, part)[0])
        logits = torch.cat(logits_parts)
        gradient = torch.cat(gradient_parts)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite SMGAA parameter gradient')
        confidence = logits.softmax(1)[:, label]
        chosen = select_author_candidate(logits, label)
        with torch.no_grad():
            chosen_theta = theta[chosen:chosen+1].detach().clone()
            delta = renderer(chosen_theta)
            if size == 88:
                delta = delta[:, :, 20:108, 20:108]
            final = (image + delta).clamp(0, 1).detach()
            if iteration == 0:
                initial = final.clone()
                initial_theta = chosen_theta.clone()
        if float(confidence.min()) <= float(config['stop_true_probability']) or iteration == steps-1:
            break
        random_step = torch.randn(step_size.shape, generator=device_rng, device=image.device)
        dtheta = (adjustable * (random_step*(renderer.high-renderer.low)/200 + step_size)).abs()
        updated = (theta.detach() + dtheta*gradient.sign()).clamp(renderer.low, renderer.high)
        revert = []
        for b in torch.nonzero(confidence > last_confidence).flatten().tolist():
            if float(torch.rand(1, generator=cpu_rng)) < .5:
                revert.append(b)
        if revert:
            updated[revert] = last_theta[revert]
        step_size = torch.where((confidence < last_confidence)[:, None, None],
                                (step_size+dtheta.abs())/2, step_size)
        theta = updated.detach()
        last_theta, last_confidence = theta.clone(), confidence.detach()
    return final, {'theta': chosen_theta.cpu(), 'scatterer_type_indices': types[chosen].tolist(),
                   'initial_image': initial.cpu(), 'initial_theta': initial_theta.cpu(),
                   'iterations': iteration+1, 'candidate_evaluations': (iteration+1)*population,
                   'selection': 'author_terminal_wrong_max_confidence_else_min_true_probability',
                   'initialization_pool': 'uniform_88x88_coordinates' if mask is None else 'provided_mask',
                   'min_true_probability': float(confidence.min()), 'render_crop_size': size}
