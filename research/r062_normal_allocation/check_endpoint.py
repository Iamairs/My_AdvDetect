"""Inspect a fixed, brightness-based allocation of the observed endpoint. No refitting."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from check_layouts import descriptors, expand, partitions
from review062 import HERE, ROOT, center, check_file, expect, load_normal, read, win_counts


def energy(x):
    return np.square(x).reshape(len(x), -1).sum(axis=1)


def rel(y, predicted):
    return float(np.sqrt(energy(predicted - y).sum() / energy(y).sum()))


def outside_mean(x, scene):
    keep = scene[:, None] != scene[None, :]
    expect(keep.any(1).all(), "Need other scenes")
    return ((keep @ x.reshape(len(x), -1)) / keep.sum(1, keepdims=True)).reshape(x.shape)


def audit(d, y, linear, total, prior, sign, weights):
    scenes = d["scene"]
    unique = np.unique(scenes)
    universe = (d["labels"][:, None] == d["labels"][None, :]) & (scenes[:, None] != scenes[None, :])
    i, j = np.where(np.triu(universe, 1))
    residual = total[:, None] - prior
    # Equal shares cancel for every balanced partition.
    np.testing.assert_allclose(np.full_like(weights, 1 / len(sign.T)) @ sign.T, 0, atol=1e-14)

    def adjust(w):
        return (w @ sign.T)[..., None] * residual

    fixed = adjust(outside_mean(weights, scenes))
    local = adjust(weights)
    predictions = dict(ridge=linear, local=linear + local, other_weights=linear + fixed,
                       swapped=linear - local, other_template=outside_mean(y, scenes))
    baseline_error = energy(linear - y)
    results = {}
    for name, pred in predictions.items():
        err = energy(pred - y)
        results[name] = dict(relative=rel(y, pred), better_than_ridge=win_counts(baseline_error - err))
    other_error = energy(predictions["other_template"] - y)
    local_error = energy(predictions["local"] - y)
    drop_changes = []
    for s in unique:
        keep = scenes != s
        drop_changes.append(1 - local_error[keep].sum() / baseline_error[keep].sum())
    return dict(images=len(y), parents=len(unique), pairs=len(i),
                predictions=results, ridge_beats_template=win_counts(other_error - baseline_error),
                paired_ridge_relative=rel(y[i] - y[j], linear[i] - linear[j]),
                paired_ridge_amplitude=float(np.sqrt(energy(linear[i] - linear[j]).sum()
                                                     / energy(y[i] - y[j]).sum())),
                local_mse_reduction=float(1 - local_error.sum() / baseline_error.sum()),
                drop_parent_range=[float(min(drop_changes)), float(max(drop_changes))],
                per_image=[dict(dev=int(idx), ridge=float(a), local=float(b))
                           for idx, a, b in zip(d["ids"], baseline_error, local_error)])


@torch.inference_mode()
def inspect(net, data, cfg, layout):
    r = yaml.safe_load(read(ROOT / cfg["regions"]))["mask"]
    sign, masks, points = partitions(r, layout)
    x = torch.from_numpy(data["pixels"])
    cells = expand(masks[:len(points)], x.shape[-1])
    low = F.interpolate(F.avg_pool2d(x, r["detail"]), size=x.shape[-2:], mode="nearest")
    coarse = torch.where(cells.any(0), low, x)
    z0, features = net.forward_with_stages(coarse)
    design = descriptors(features[1], masks[len(points):])
    with np.load(ROOT / cfg["linear"], allow_pickle=False) as a:
        pred = ((design - a["offset"]) / a["scale"]) @ a["beta"] + a["bias"]
    linear = center(pred[:, :, 0] - pred[:, :, 1])
    prior = center(pred.sum(2))
    # Group-average linear regression predicts the same sum regardless of grouping.
    expect(np.ptp(prior, axis=1).max() < cfg["check"]["max_logit_difference"], "Group sum drift")
    total = center((net(x).double() - z0.double()).numpy())
    amplitude = coarse.flatten(1).double().square() @ cells.flatten(1).double().T
    expect((amplitude.sum(1) > 0).all(), "Empty region set")
    weights = (amplitude / amplitude.sum(1, keepdim=True)).numpy()
    with np.load(ROOT / cfg["output"] / (layout + ".npz"), allow_pickle=False) as a:
        np.testing.assert_array_equal(data["ids"], a["ids"])
        np.testing.assert_array_equal(sign, a["sign"])
        np.testing.assert_allclose(linear, a["ridge"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(total, a["full"], atol=1e-7, rtol=0)
        return audit(data, a["observed"], linear, total, prior, sign, weights)


def main():
    cfg = yaml.safe_load(read(HERE / "protocol.yaml"))
    check_file(ROOT / "src/advdetect/models/mstar.py", cfg["check"]["model_sha256"])
    sys.path.insert(0, str(ROOT / "src"))
    from advdetect.models.mstar import MstarResNet18

    torch.set_num_threads(cfg["check"]["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    data, names = load_normal(cfg)
    payload = torch.load(ROOT / cfg["weights"], weights_only=True, map_location="cpu")
    model = MstarResNet18(payload).eval().requires_grad_(False)
    expect(model.classes == names, "Class order")
    results = {"inputs": cfg["sha256"]}
    for layout in cfg["check"]["layouts"]:
        result = inspect(model, data, cfg, layout)
        print(layout, {k: v for k, v in result.items() if k != "per_image"})
        results[layout] = result
    path = ROOT / cfg["output"] / "endpoint.json"
    if path.exists():
        expect(json.loads(read(path)) == results, "Preserve previous output")
    else:
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
