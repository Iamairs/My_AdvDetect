"""Numerical equivalence on an official released image and mask; no ASR claim."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import contextlib
import copy
import io
import json
import zipfile
from types import SimpleNamespace
import torch
from torch import nn
from advdetect.attacks.standard.scattering import ASCMRenderer, smgaa_one, initialize_theta
from advdetect.attacks.standard.sar import sraw
from advdetect.utils.artifacts import save_json, sha256_file
from research.r016_sar_attack_reproduction.oracles import smgaa_author, sraw_author, author_smgaa_loop_node


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.fc = nn.Linear(4, 10)
    def forward(self, x):
        return self.fc(self.conv(x).tanh().mean((2, 3)))


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda:0')
    out = ROOT/'outputs/sar_attack_reproduction/author_code_verification_20261116'
    out.mkdir(parents=True, exist_ok=True)
    save_json(out/'verification.json', {'status': 'running'})
    archive = ROOT/'cache/sar_attack_sources/smgaa_author_testset.zip'
    with zipfile.ZipFile(archive) as z:
        name = '2S1/HB14935.pt'
        pack = torch.load(io.BytesIO(z.read(name)), map_location='cpu', weights_only=True)
    image, mask = pack[0].to(device), pack[1, 0, 0]
    torch.manual_seed(8)
    model = FixtureModel().to(device).eval().requires_grad_(False)
    ns = smgaa_author()
    renderer = ASCMRenderer().to(device)
    ns['set_seed'](19)
    original, _, _ = ns['init_theta'](2, 3, mask.to(device))
    theta, _, _ = initialize_theta(2, 3, mask, 19, device)
    torch.testing.assert_close(theta, original, atol=0, rtol=0)
    t1 = theta.detach().requires_grad_(True); y1 = ns['ASCimaging'](t1)
    g1 = torch.autograd.grad(y1.square().sum(), t1)[0]
    t2 = theta.detach().requires_grad_(True); y2 = renderer(t2)
    g2 = torch.autograd.grad(y2.square().sum(), t2)[0]
    torch.testing.assert_close(y1, y2, atol=3e-7, rtol=3e-5)
    torch.testing.assert_close(g1, g2, atol=4e-5, rtol=3e-3)
    records = []
    for seed in (9, 21):
        ns['set_seed'](seed)
        args = SimpleNamespace(nb_asc=2, popbatch=3, restart=1, maxiter=4, SAVE=False, model='fixture')
        target = torch.tensor([0], device=device)
        ns.update(args=args, data=image, seg=mask.to(device), target=target, gt_label=0, testModel=model,
                  flag=0, lastconf_ret=1., targetexpand=target.expand(args.popbatch), lce=nn.CrossEntropyLoss(),
                  iter=1, sucessatk=0)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(author_smgaa_loop_node(), ns)
        expected = ns['lastadvdata'][None, None]
        cfg = dict(population=3, steps=4, scatterers=2, microbatch=3, render_crop_size=88,
                   suppression=1., stop_true_probability=.1)
        actual, info = smgaa_one(model, image, 0, cfg, seed=seed, mask=mask, renderer=renderer)
        error = float((expected-actual).abs().max())
        torch.testing.assert_close(expected, actual, atol=4e-6, rtol=3e-5)
        records.append({'seed': seed, 'max_image_error': error, 'steps': info['iterations']})
    upstream = sraw_author()['SRAWAttack'](model, steps=3, num_warping=3, device=device)
    torch.manual_seed(29)
    with contextlib.redirect_stdout(io.StringIO()):
        expected = upstream.perturb_batch(image, torch.tensor([0], device=device))
    cfg = dict(mesh_height=3, mesh_width=3, center_noise_scale=.3, edge_noise_scale=.5,
               steps=3, rho=.01, decay=1., initial_std_scale=.05, num_warping=3)
    torch.manual_seed(29)
    actual, _ = sraw(model, image, torch.tensor([0], device=device), cfg)
    gpu_error = float((expected-actual).abs().max())
    # CUDA bilinear grid-sample backward uses nondeterministic atomic adds.
    # Quantify the original implementation's own seed-identical variability.
    torch.manual_seed(29)
    with contextlib.redirect_stdout(io.StringIO()):
        author_repeat = upstream.perturb_batch(image, torch.tensor([0], device=device))
    self_error = float((expected-author_repeat).abs().max())
    cpu_model = copy.deepcopy(model).cpu()
    cpu_image, cpu_labels = image.cpu(), torch.tensor([0])
    cpu_author = sraw_author()['SRAWAttack'](cpu_model, steps=3, num_warping=3, device=torch.device('cpu'))
    torch.manual_seed(29)
    with contextlib.redirect_stdout(io.StringIO()):
        cpu_expected = cpu_author.perturb_batch(cpu_image, cpu_labels)
    torch.manual_seed(29)
    cpu_actual, _ = sraw(cpu_model, cpu_image, cpu_labels, cfg)
    torch.testing.assert_close(cpu_expected, cpu_actual, atol=2e-5, rtol=2e-5)
    # 2e-4 on [0,1] is 0.051 of one uint8 gray level, specified separately
    # from the stricter deterministic CPU routine check, not a bitwise claim.
    if gpu_error > max(2e-4, 4*self_error):
        raise AssertionError(f'GPU SRAW differs beyond the declared tolerance: {gpu_error}; author repeat={self_error}')
    torch.testing.assert_close(model(expected).argmax(1), model(actual).argmax(1))
    result = {'status': 'passed', 'fixture': name, 'fixture_archive_sha256': sha256_file(archive),
              'fixture_scope': 'official SMGAA released test image+mask; toy differentiable classifier; numerical equivalence only',
              'smgaa_initial_parameters_exact': True, 'renderer_max_abs_error': float((y1-y2).abs().max()),
              'renderer_gradient_max_abs_error': float((g1-g2).abs().max()), 'smgaa_author_full_loop_cases': records,
              'sraw_author_CPU_full_loop_max_abs_error': float((cpu_expected-cpu_actual).abs().max()),
              'sraw_author_GPU_full_loop_max_abs_error': gpu_error,
              'sraw_author_GPU_self_repeat_max_abs_error': self_error,
              'sraw_GPU_note': 'CUDA grid_sample backward is nondeterministic; CPU equivalence and explicit GPU tolerance are reported separately',
              'verification_script_sha256': sha256_file(Path(__file__)),
              'author_smgaa_commit': 'c8c5d2cad63b2a79a88becfc4030558e48fb47c2',
              'author_sraw_commit': '2bb1d62b4cea2ecc5f825f74d1b7161eb2ceba5e'}
    save_json(out/'verification.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
