"""Frozen ResNet18. Read archived inputs only after fitting and calibration."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/r063_libre_pfd"))
from base063 import classifier, d, fold, pace

CFG = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / CFG["output"]
MODEL = CFG["model"]


class GuidedReLU(nn.Module):
    def forward(self, x):
        # Clamp the incoming gradient. ReLU's own derivative applies the forward mask.
        y = F.relu(x)
        if y.requires_grad:
            y.register_hook(lambda grad: grad.clamp_min(0))
        return y


def guided_copy(net):
    guided = deepcopy(net)
    for layer in guided.modules():
        for name, child in layer.named_children():
            if isinstance(child, nn.ReLU):
                setattr(layer, name, GuidedReLU())
    assert not any(isinstance(m, nn.ReLU) for m in guided.modules())
    probe = torch.tensor([-1., 1., 1.], requires_grad=True)
    GuidedReLU()(probe).backward(torch.tensor([1., -1., 2.]))
    torch.testing.assert_close(probe.grad, torch.tensor([0., 0., 2.]))
    return guided


def signals(net, guided, x):
    features = []
    hook = getattr(net.backbone, CFG["layer"]).register_forward_hook(
        lambda module, inputs, out: features.append(out))
    try:
        logits = net(x.requires_grad_())
    finally:
        hook.remove()
    activation, = features
    assert activation.shape[1:] == (256, 8, 8)
    value, pred = logits.max(dim=1)
    gradient, = torch.autograd.grad(value.sum(), activation)
    activation = activation.detach()
    weighted = activation * gradient.mean((2, 3), keepdim=True)
    cam = weighted.sum(dim=1, keepdim=True).relu()
    guided_logits = guided(x)
    torch.testing.assert_close(guided_logits.detach(), logits.detach(), atol=1e-5, rtol=1e-5)
    guided_score = guided_logits.gather(1, pred[:, None])
    bp, = torch.autograd.grad(guided_score.sum(), x)
    upsampled = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return pred, {
        "activation": activation,
        "gradient": gradient,
        "weighted": weighted,
        "product": activation * gradient,
        "cam": cam,
        "guided_cam": bp * upsampled,
        "guided_bp": bp,
        "logits": logits.detach(),
    }


def batches(net, guided, images):
    for batch in torch.from_numpy(images).split(CFG["batch"]):
        pace()
        pred, maps = signals(net, guided, batch.cuda())
        yield pred.cpu(), {k: v.flatten(1).cpu() for k, v in maps.items()}


def fit_centers(net, guided):
    totals = {}
    counts = torch.zeros(len(net.classes), dtype=torch.long)
    for pred, maps in batches(net, guided, d.clean(CFG["fit"])):
        counts += pred.bincount(minlength=len(counts))
        for key, x in maps.items():
            if key not in totals:
                totals[key] = torch.zeros(len(counts), x.shape[1], dtype=torch.float64)
            totals[key].index_add_(0, pred, x.double())
    assert counts.min() > 0
    print("fit counts", counts.tolist(), flush=True)
    return {k: (v / counts[:, None]).float() for k, v in totals.items()}


def measure(net, guided, images, centers):
    predictions = []
    parts = []
    for pred, maps in batches(net, guided, images):
        predictions.append(pred)
        scores = {}
        for key, x in maps.items():
            ref = centers[key][pred]
            scores[key] = (x - ref).norm(dim=1)
            scores[key + "_norm"] = x.norm(dim=1)
            scores[key + "_angle"] = 1 - F.cosine_similarity(x, ref, dim=1, eps=1e-15)
        parts.append(torch.stack(list(scores.values()), dim=1))
    result = torch.cat(parts).numpy()
    assert np.isfinite(result).all()
    return torch.cat(predictions).numpy(), result, list(scores)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d.P["thermal"] = CFG["thermal"]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = classifier(MODEL).cuda().requires_grad_(False).eval()
    guided = guided_copy(net)
    centers = fit_centers(net, guided)
    _, cal, names = measure(net, guided, d.clean(CFG["calibration"]), centers)
    rank = int(np.ceil((len(cal) + 1) * (1 - CFG["alpha"]))) - 1
    arrays = dict(cal=cal, threshold=np.sort(cal, axis=0)[rank], names=np.array(names))
    print("calibrated", len(cal), "rank", rank+1, flush=True)
    normal = d.clean("normal")
    base = d.subset(MODEL, "normal")
    np.testing.assert_array_equal(base["ids"], np.arange(len(normal)))
    for tag in ["normal", *d.TAGS]:
        info = d.subset(MODEL, tag)
        keep = info["fold"] == fold["test"]
        if tag != "normal":
            keep &= info["success"]
        ids = info["ids"][keep]
        assert np.all(base["fold"][ids] == fold["test"])
        if tag == "normal":
            images = normal[ids]
        else:
            assert (base["pred"][ids] == base["label"][ids]).all()
            images = d.cached(MODEL, tag, normal)[keep]
        pred, matrix, keys = measure(net, guided, images, centers)
        assert keys == names
        changed = pred != info["pred"][keep]
        if tag == "normal":
            assert not changed.any()
        else:
            # Near-boundary archives may flip at different FP32 batch sizes.
            valid = pred != base["label"][ids]
            ids, matrix, pred = ids[valid], matrix[valid], pred[valid]
        arrays[tag] = matrix
        arrays[tag + "_ids"] = ids
        arrays[tag + "_pred"] = pred
        print(tag, len(ids), "of", keep.sum(), "changed", changed.sum(), flush=True)
    d.store_pack(OUT / "scores.npz", arrays, dict(
        config=CFG, code=d.digest(Path(__file__)), manifest=d.P["manifest"],
        model=d.inventory(MODEL)[1]["checkpoint_sha256"], fold=fold["test"],
        tags=d.TAGS, max_temperature=pace.maximum, torch=str(torch.__version__)))


if __name__ == "__main__":
    main()
