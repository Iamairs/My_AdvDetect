"""Predict layer3 from layer2 and layer4, varying only the CAM representation."""
from pathlib import Path
import csv
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/r063_libre_pfd"))
from base063 import classifier, d, fold, pace

P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
MODEL = P["model"]
MODES = ("signed", "split", "channels")


def contribution_maps(net, x):
    b = net.backbone
    stem = b.maxpool(b.relu(b.bn1(b.conv1(net.normalize(x)))))
    early = b.layer2(b.layer1(stem)).requires_grad_()
    middle = b.layer3(early)
    late = b.layer4(middle)
    logits = b.fc(b.avgpool(late).flatten(1))
    pred = logits.argmax(1)
    others = logits.masked_fill(F.one_hot(pred, logits.shape[1]).bool(), -torch.inf)
    margin = logits.gather(1, pred[:, None]).flatten() - others.logsumexp(1)
    layers = (early, middle, late)
    gradients = torch.autograd.grad(margin.sum(), layers)
    maps = [a.detach() * g.mean((2, 3), keepdim=True) for a, g in zip(layers, gradients)]
    return pred, maps


def encode(x, mode):
    if mode == "channels":
        return x
    cam = x.sum(dim=1, keepdim=True)
    if mode == "signed":
        return torch.cat([cam.relu(), (-cam).relu()], 1)
    pos = x.relu().sum(dim=1, keepdim=True)
    neg = (-x).relu().sum(dim=1, keepdim=True)
    torch.testing.assert_close(pos - neg, cam, atol=1e-5, rtol=1e-4)
    return torch.cat([pos, neg], 1)


def capture(net, images):
    predictions = []
    parts = {mode: [] for mode in MODES}
    for batch in torch.from_numpy(images).split(P["feature_batch"]):
        pace()
        pred, maps = contribution_maps(net, batch.cuda())
        predictions.append(pred.cpu())
        for mode in MODES:
            early, middle, late = [encode(t, mode) for t in maps]
            inputs = torch.cat([F.avg_pool2d(early, 2),
                                F.interpolate(late, size=8, mode="bilinear", align_corners=False)], 1)
            parts[mode].append((inputs.cpu(), middle.cpu()))
    data = {k: tuple(torch.cat(block) for block in zip(*pairs)) for k, pairs in parts.items()}
    return torch.cat(predictions).numpy(), data


def fit(inputs, target, seed):
    torch.manual_seed(seed)
    width = P["width"]
    model = nn.Sequential(nn.Conv2d(inputs.shape[1], width, 1), nn.GELU(),
                          nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                          nn.Conv2d(width, target.shape[1], 1)).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=P["lr"])
    # layer2 and layer4 contain 128 and 512 channels, or two maps each after reduction.
    sizes = (128, 512) if inputs.shape[1] == 640 else (2, 2)
    x = inputs.cuda()
    scales = [v.square().mean().sqrt().expand(v.shape[1]) for v in x.split(sizes, dim=1)]
    input_scale = torch.cat(scales).reshape(1, -1, 1, 1)
    x = x / input_scale
    y = target.cuda()
    target_scale = y.square().mean().sqrt()
    y = y / target_scale
    generator = torch.Generator().manual_seed(seed)
    for _ in range(P["steps"]):
        pace()
        ids = torch.randint(len(x), (P["train_batch"],), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x[ids]), y[ids])
        loss.backward()
        optimizer.step()
    return model.eval(), input_scale, target_scale


@torch.no_grad()
def score(features, heads):
    results = {}
    for mode, (inputs, target) in features.items():
        results[mode + "_rms"] = target.square().mean((1, 2, 3)).sqrt().numpy()
        for seed in P["seeds"]:
            model, xscale, yscale = heads[mode, seed]
            values = []
            for x, y in zip(inputs.split(P["feature_batch"]), target.split(P["feature_batch"])):
                pace()
                error = model(x.cuda() / xscale) - y.cuda() / yscale
                values.append(error.square().mean((1, 2, 3)).sqrt().cpu())
            results[f"{mode}_{seed}"] = torch.cat(values).numpy()
    matrix = np.stack(list(results.values()), axis=1)
    assert np.isfinite(matrix).all()
    return list(results), matrix


def report(arrays, tags):
    details, summary = [], []
    for j, name in enumerate(arrays["names"]):
        clean = arrays["normal"][:, j]
        cut = arrays["threshold"][j]
        values = []
        for tag in tags:
            adv = arrays[tag][:, j]
            truth = np.r_[np.zeros(len(clean)), np.ones(len(adv))]
            scores = np.r_[clean, adv]
            fpr, tpr, _ = roc_curve(truth, scores, drop_intermediate=False)
            metrics = dict(auc=roc_auc_score(truth, scores),
                           tpr05=tpr[fpr <= P["alpha"]].max(), fixed_tpr=(adv > cut).mean())
            values.append(metrics)
            details.append(dict(signal=name, attack=tag, n=len(adv), **metrics))
        row = dict(signal=name, threshold=cut, fixed_fpr=(clean > cut).mean(),
                   **{k: np.mean([v[k] for v in values]) for k in values[0]})
        summary.append(row)
        print(name, *(f"{row[k]:.4f}" for k in ("auc", "tpr05", "fixed_fpr", "fixed_tpr")))
    for file, rows in (("summary.csv", summary), ("attacks.csv", details)):
        with (OUT / file).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    d.P["thermal"] = P["thermal"]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = classifier(MODEL).cuda().eval().requires_grad_(False)
    _, training = capture(net, d.clean("fit"))
    heads = {}
    for mode in MODES:
        for seed in P["seeds"]:
            heads[mode, seed] = fit(*training[mode], seed)
        print("fitted", mode, flush=True)
    del training
    _, calibration = capture(net, d.clean("cal17"))
    names, cal = score(calibration, heads)
    rank = int(np.ceil((len(cal) + 1) * (1 - P["alpha"]))) - 1
    arrays = dict(cal=cal, threshold=np.sort(cal, axis=0)[rank], names=np.array(names))
    binding = dict(model=d.inventory(MODEL)[1]["checkpoint_sha256"], manifest=d.P["manifest"])
    prior = d.read_pack(ROOT / P["reference"], binding)
    normal = d.clean("normal")
    for tag in ["normal", *d.TAGS]:
        meta = d.subset(MODEL, tag)
        ids = prior[tag + "_ids"]
        positions = {int(k): i for i, k in enumerate(meta["ids"])}
        take = np.array([positions[int(k)] for k in ids])
        assert (meta["fold"][take] == fold["test"]).all()
        if tag == "normal":
            images = normal[ids]
        else:
            assert meta["success"][take].all()
            images = d.cached(MODEL, tag, normal)[take]
        predictions, features = capture(net, images)
        np.testing.assert_array_equal(predictions, prior[tag + "_pred"])
        keys, arrays[tag] = score(features, heads)
        assert keys == names
        arrays[tag + "_ids"] = ids
        print(tag, len(ids), flush=True)
    d.store_pack(OUT / "scores.npz", arrays, dict(
        **binding, protocol=P, code=d.digest(Path(__file__)), reference=d.digest(ROOT / P["reference"]),
        max_temperature=pace.maximum, torch=str(torch.__version__)))
    report(arrays, d.TAGS)


if __name__ == "__main__":
    main()
