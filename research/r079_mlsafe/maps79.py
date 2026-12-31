"""Compute raw class-conditional saliency maps. One guided input gradient per image."""
import torch
from torch.nn import functional as F
from common79 import P, pace


def extract(models, batch, raw_convs=False):
    net, guided = models
    taps = P["layers"] + (P["conv_layers"] if raw_convs else [])
    saved = {}

    def capture(name):
        def hook(module, inputs, output):
            saved[name] = output
        return hook

    handles = [net.backbone.get_submodule(t).register_forward_hook(capture(t)) for t in taps]
    x = batch.cuda().requires_grad_()
    try:
        logits = net(x)
    finally:
        for h in handles:
            h.remove()
    score, pred = logits.max(dim=1)
    activations = [saved[t] for t in taps]
    gradients = torch.autograd.grad(score.sum(), activations)
    pairs = [(a.detach(), g) for a, g in zip(activations, gradients)]
    guided_logits = guided(x)
    torch.testing.assert_close(logits.detach(), guided_logits.detach(), rtol=1e-5, atol=1e-5)
    target = guided_logits.gather(1, pred[:, None])
    bp, = torch.autograd.grad(target.sum(), x)
    return pred.detach(), pairs, bp


def cam(pairs, size):
    maps = []
    for activation, gradient in pairs:
        weighted = activation * gradient.mean((2, 3), keepdim=True)
        coarse = weighted.sum(1, keepdim=True).relu()
        maps.append(F.interpolate(coarse, size=size, mode="bilinear", align_corners=False))
    return torch.cat(maps, dim=1)


def map_batches(models, images, raw_convs=False):
    for batch in torch.from_numpy(images).split(P["feature_batch"]):
        pace()
        pred, pairs, bp = extract(models, batch, raw_convs)
        count = len(P["layers"])
        coarse = cam(pairs[:count], bp.shape[-2:])
        maps = {"guided": coarse * bp, "cam": coarse, "bp": bp}
        if raw_convs:
            maps["conv"] = cam(pairs[count:], bp.shape[-2:]) * bp
        yield pred, maps, pairs[:count]
