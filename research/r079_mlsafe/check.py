"""Independent checks for the GLCM convention and multi-layer extraction."""
import numpy as np
from skimage.feature import graycomatrix, graycoprops
import torch

from common79 import networks, d, P
from maps79 import map_batches
from inputs79 import GuidedReLU
from texture79 import features


def check_texture():
    levels = P["texture"]["levels"]
    rng = np.random.default_rng(15)
    q = rng.integers(levels, size=(11, 9), dtype=np.uint8)
    raw = 2 * q.astype(np.float32) / (levels - 1) - 1
    maps = torch.from_numpy(np.stack([raw, np.zeros_like(raw)]))[:, None]
    result = features(maps, torch.ones(1)).numpy()
    p = graycomatrix(q, [1], np.arange(4)*np.pi/4, levels=levels, symmetric=True)
    p = p.sum(axis=3, keepdims=True).astype(np.float64)
    p /= p.sum()
    valid = p[p > 0]
    z = (raw - raw.mean()) / raw.std()
    expected = [graycoprops(p, "contrast").item(), graycoprops(p, "dissimilarity").item(),
                (valid * np.log(valid)).sum(), graycoprops(p, "ASM").item(),
                graycoprops(p, "homogeneity").item(), graycoprops(p, "correlation").item(),
                raw.mean(), raw.std(), (z**3).mean(), (z**4).mean()]
    np.testing.assert_allclose(result[0, 0], expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(result[1, 0], [0, 0, 0, 1, 1, 1, 0, 0, 0, 0], atol=1e-6)
    gpu = features(maps.cuda(), torch.ones(1).cuda()).cpu().numpy()
    np.testing.assert_allclose(result, gpu, rtol=1e-5, atol=1e-6)


def check_maps():
    probe = torch.tensor([-1., 1., 1.], requires_grad=True)
    GuidedReLU()(probe).backward(torch.tensor([1., -1., 2.]))
    torch.testing.assert_close(probe.grad, torch.tensor([0., 0., 2.]))
    models = networks()
    images = d.clean("fit")[:8]
    pred, maps, pairs = next(map_batches(models, images, raw_convs=True))
    # Independently differentiate a single layer and calculate its guided map.
    x = torch.from_numpy(images).cuda().requires_grad_()
    captured = []
    net, guided = models
    hook = net.backbone.layer3.register_forward_hook(lambda m, args, out: captured.append(out))
    try:
        logits, classes = net(x).max(dim=1)
    finally:
        hook.remove()
    gradient, = torch.autograd.grad(logits.sum(), captured)
    target = guided(x).gather(1, classes[:, None])
    bp, = torch.autograd.grad(target.sum(), x)
    coarse = (captured[0].detach() * gradient.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
    enlarged = torch.nn.functional.interpolate(coarse, x.shape[-2:], mode="bilinear", align_corners=False)
    torch.testing.assert_close(pred, classes)
    torch.testing.assert_close(maps["guided"][:, 3:4], bp * enlarged, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(maps["bp"], bp)
    torch.testing.assert_close(pairs[3][0], captured[0])
    torch.testing.assert_close(pairs[3][1], gradient)
    torch.testing.assert_close(maps["guided"], maps["bp"] * maps["cam"])
    print("tap resolutions", [x.shape[-1] for x, _ in pairs])


if __name__ == "__main__":
    check_texture()
    check_maps()
    print("GLCM, constant maps, CPU/GPU, guided BP, single vs multi-layer checks passed")
