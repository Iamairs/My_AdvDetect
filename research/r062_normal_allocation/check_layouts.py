"""Tiny ordinary-image check of the additive assumption, using the frozen classifier."""
import copy
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from review062 import (HERE, ROOT, center, check_file, expect, load_normal, pairing,
                       read, summarize, win_counts)


def partitions(locations, layout):
    points = np.array(locations["a"] + locations["b"])
    size = locations["side"]
    if layout == "reflected_mask":
        points[:, 1] = size - 1 - points[:, 1]
    else:
        expect(layout == "original", "Unknown layout")
    k = len(points)
    expect(k == 16 and np.unique(points, axis=0).shape[0] == k, "Locations")
    code = np.ones((1, 1), dtype=np.int64)
    while len(code) < k:
        code = np.kron(code, [[1, 1], [1, -1]])
    np.testing.assert_array_equal(code @ code.T, k * np.eye(k))
    signs = code[1:].copy()
    signs[[0, 7]] = signs[[7, 0]]  # first contrast is the archived A against B
    np.testing.assert_array_equal(signs[0], np.repeat([1, -1], k // 2))
    np.testing.assert_array_equal(signs.sum(1), np.zeros(k - 1))
    reveal = np.concatenate([np.eye(k, dtype=bool), signs > 0, signs < 0])
    selected = np.zeros((len(reveal), size, size), dtype=bool)
    selected[:, points[:, 0], points[:, 1]] = reveal
    return signs, torch.from_numpy(selected[:, None]), points


def expand(x, size):
    return F.interpolate(x.float(), (size, size), mode="nearest").bool()


def descriptors(feature, masks):
    # Same group means, coordinates and global vector as r060.
    grid = torch.linspace(-1, 1, 16)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    loc = torch.stack([x, y, x.square(), y.square(), x * y]).flatten(1)
    merged = torch.cat([feature.flatten(2), loc[None].expand(len(feature), -1, -1)], 1)
    w = expand(masks, 16).flatten(1).float()
    pooled = (merged @ (w / w.sum(1, keepdim=True)).T).transpose(1, 2)
    left, right = pooled.chunk(2, dim=1)
    glob = feature.mean((2, 3))[:, None].expand(-1, left.shape[1], -1)
    return torch.stack([torch.cat([a, b, glob], -1) for a, b in
                        ((left, right), (right, left))], 2).numpy().astype(float)


def relative_rms(actual, approx):
    axes = tuple(range(1, actual.ndim))
    denominator = np.sum(actual ** 2, axis=axes)
    expect(np.all(denominator > 0), "Zero change, check protocol before computing a ratio")
    return np.sqrt(np.sum((actual - approx) ** 2, axis=axes) / denominator)


def summarize_layout(d, signs, ones, observed, full_change, predicted):
    approx = np.einsum("pr,nrk->npk", signs, ones)
    err = relative_rms(observed, approx)
    full_err = relative_rms(full_change, ones.sum(1))
    outside = d["scene"][:, None] != d["scene"][None, :]
    double = outside & (d["labels"][:, None] == d["labels"][None, :])
    i, j = np.where(np.triu(double, k=1))
    measured = observed.reshape(len(d["ids"]), -1)
    linear = predicted.reshape(len(d["ids"]), -1)
    gaps = pairing(linear, measured, i, j)
    mean_elsewhere = (outside @ measured) / outside.sum(1, keepdims=True)
    correct = (mean_elsewhere.reshape(observed.shape) * observed).sum(-1)
    return dict(images=len(err), parents=len(set(d["scene"])),
                contrast_median=float(np.median(err)), contrast_max=float(err.max()),
                better_than_zero=int(np.sum(err < 1)), full_median=float(np.median(full_err)),
                other_scene_template=win_counts(correct),
                ridge_paired=win_counts(gaps),
                by_image=[dict(dev=int(k), contrast=float(e), full=float(f))
                          for k, e, f in zip(d["ids"], err, full_err)])


@torch.inference_mode()
def replay_complete(model, data, opt):
    """Replay r058 on the original GPU and verify the CPU reference separately."""
    x = torch.from_numpy(data["pixels"])
    full = model(x).numpy().astype(float)
    high = copy.deepcopy(model).double()(x.double()).numpy()
    # r058 captures complete batches. No additional images are read for padding.
    batch = opt["batch"]
    pad = (-len(x)) % batch
    x_cuda = torch.cat([x, x[:pad]]).cuda()
    net = copy.deepcopy(model).cuda()

    def replay(tf32):
        with torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                        deterministic=False, allow_tf32=tf32):
            parts = [net.forward_with_stages(g)[0] for g in x_cuda.split(batch)]
            return torch.cat(parts)[:len(x)].cpu().numpy().astype(float)

    expect(not torch.backends.cuda.matmul.allow_tf32, "r058 used FP32 matrix multiplication")
    original = replay(True)
    fp32 = replay(False)
    errors = dict(r058_tf32=float(np.max(abs(data["full"] - original))),
                  fp32_cpu_cuda=float(np.max(abs(fp32 - full))),
                  cpu_fp32_double=float(np.max(abs(full - high))))
    expect(max(errors.values()) < opt["max_logit_difference"], "Full logits mismatch")
    np.testing.assert_array_equal(full.argmax(1), data["full"].argmax(1))
    errors.update(r058_cpu_difference=float(np.max(abs(full - data["full"]))),
                  device=torch.cuda.get_device_name())
    return full, errors


@torch.inference_mode()
def probe(model, data, cfg, layout, names, full):
    r = yaml.safe_load(read(ROOT / cfg["regions"]))["mask"]
    signs, masks, points = partitions(r, layout)
    x = torch.from_numpy(data["pixels"])
    low = F.interpolate(F.avg_pool2d(x, r["detail"]), size=x.shape[-2:], mode="nearest")
    reveal = expand(masks, x.shape[-1])
    coarse = torch.where(reveal.any(0), low, x)
    opt = cfg["check"]
    z0, features = model.forward_with_stages(coarse)
    xf = descriptors(features[1], masks[len(points):])
    with np.load(ROOT / cfg["linear"], allow_pickle=False) as ref:
        yhat = (xf - ref["offset"]) / ref["scale"] @ ref["beta"] + ref["bias"]
    predicted = center(yhat[:, :, 0] - yhat[:, :, 1])
    # Using the actual hidden values is limited to measuring responses.
    outputs = []
    for xi, ci in zip(x, coarse):
        views = torch.where(reveal, xi, ci)
        expect(views.min().item() >= 0 and views.max().item() <= 1, "Input range")
        parts = [model(batch) for batch in views.split(opt["batch"])]
        outputs.append(torch.cat(parts).numpy())
    states = np.stack(outputs).astype(float)
    z0 = z0.numpy().astype(float)
    singles = center(states[:, :len(points)] - z0[:, None])
    left, right = np.split(states[:, len(points):], 2, axis=1)
    obs = center(left - right)
    total = center(full - z0)
    result = summarize_layout(data, signs, singles, obs, total, predicted)
    result.update(locations=points.tolist())
    if layout == "original":
        target = np.stack([left[:, 0], right[:, 0]], axis=1) - z0[:, None]
        diff = max(np.max(abs(data["z0"] - z0)), np.max(abs(data["target"] - target)))
        desc = np.max(abs(data["features"] - xf[:, 0]))
        expect(diff < opt["max_logit_difference"], "r060 logits mismatch")
        expect(desc < opt["max_descriptor_difference"], "r060 masked features mismatch")
        check = summarize(dict(data, full=full, z0=z0, target=target), names, cfg)
        result.update(r060_max_error=float(diff), descriptor_max_error=float(desc),
                      cpu_review={k: v for k, v in check.items() if k not in ("comparisons", "pairs")})
    return result, dict(ids=data["ids"], sign=signs, single=singles, observed=obs,
                        full=total, ridge=predicted)


def main():
    cfg = yaml.safe_load(read(HERE / "protocol.yaml"))
    check_file(ROOT / "src/advdetect/models/mstar.py", cfg["check"]["model_sha256"])
    sys.path.insert(0, str(ROOT / "src"))
    from advdetect.models.mstar import MstarResNet18

    torch.set_num_threads(cfg["check"]["cpu_threads"])
    data, names = load_normal(cfg)
    payload = torch.load(ROOT / cfg["weights"], weights_only=True, map_location="cpu")
    model = MstarResNet18(payload).eval().requires_grad_(False)
    expect(model.classes == names, "Class order")
    full, errors = replay_complete(model, data, cfg["check"])
    print("complete", errors)
    torch.use_deterministic_algorithms(True)
    out = ROOT / cfg["output"]
    out.mkdir(exist_ok=True, parents=True)
    for layout in cfg["check"]["layouts"]:
        result, arrays = probe(model, data, cfg, layout, names, full)
        result.update(torch=str(torch.__version__), numpy=np.__version__, inputs=cfg["sha256"],
                      complete_replay=errors)
        archive = out / (layout + ".npz")
        report = out / (layout + ".json")
        if archive.exists() or report.exists():
            with np.load(archive, allow_pickle=False) as saved:
                for key, value in arrays.items():
                    np.testing.assert_allclose(value, saved[key], rtol=0, atol=1e-7)
            expect(json.loads(read(report)) == result, "Preserve previous output")
        else:
            np.savez_compressed(archive, **arrays)
            report.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
                              + "\n", encoding="utf-8")
        print(layout, {k: v for k, v in result.items() if k not in ("locations", "by_image", "inputs")})


if __name__ == "__main__":
    main()
