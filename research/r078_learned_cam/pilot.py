"""Learn spatial and channel weights while preserving each sign's total contribution."""
from pathlib import Path
import csv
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
from evaluate063 import external
from sklearn.metrics import roc_auc_score, roc_curve

P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
MODEL = P["model"]
MODES = ("fixed", "context", "all", "wide")


def capture(net, images):
    backbone = net.backbone
    pred, chunks = [], []
    for batch in torch.from_numpy(images).split(P["feature_batch"]):
        pace()
        x = net.normalize(batch.cuda())
        stem = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(x))))
        early = backbone.layer2(backbone.layer1(stem)).requires_grad_()
        middle = backbone.layer3(early)
        late = backbone.layer4(middle)
        logits = backbone.fc(backbone.avgpool(late).flatten(1))
        chosen = logits.argmax(1)
        others = logits.masked_fill(F.one_hot(chosen, logits.shape[1]).bool(), -torch.inf)
        margin = logits.gather(1, chosen[:, None]).flatten() - others.logsumexp(1)
        layers = (early, middle, late)
        gradients = torch.autograd.grad(margin.sum(), layers)
        chunks.append([torch.cat([a.detach(), g], 1).cpu() for a, g in zip(layers, gradients)])
        pred.append(chosen.cpu())
    return torch.cat(pred).numpy(), [torch.cat(block) for block in zip(*chunks)]


def signed_parts(contributions):
    return torch.cat([contributions.relu().sum(1, keepdim=True),
                      (-contributions).relu().sum(1, keepdim=True)], 1)


class Saliency(nn.Module):
    def __init__(self, channels, learn):
        super().__init__()
        self.register_buffer("scale", torch.ones(1, 2 * channels, 1, 1))
        self.gate = None
        if learn:
            width = P["gate_width"]
            self.gate = nn.Sequential(nn.Conv2d(2 * channels, width, 1), nn.GELU(),
                                      nn.Conv2d(width, channels, 1))
            # Start from uniform weights, matching the fixed split CAM.
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, pair):
        activation, gradient = pair.chunk(2, dim=1)
        contribution = activation * gradient.mean((2, 3), keepdim=True)
        base = signed_parts(contribution)
        if self.gate is None:
            return base
        weights = 1 + P["gate_range"] * self.gate(pair / self.scale).tanh()
        maps = signed_parts(contribution * weights)
        mass = base.sum((2, 3), keepdim=True)
        return maps * (mass / maps.sum((2, 3), keepdim=True).clamp_min(1e-20))


def align(maps):
    early, middle, late = maps
    return (F.avg_pool2d(early, 2), middle,
            F.interpolate(late, size=8, mode="bilinear", align_corners=False))


class Detector(nn.Module):
    def __init__(self, mode):
        super().__init__()
        width = P["wide_width"] if mode == "wide" else P["width"]
        self.predict = nn.Sequential(nn.Conv2d(4, width, 1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, 2, 1))
        self.views = nn.ModuleList([
            Saliency(channels, mode == "all" or (mode == "context" and i != 1))
            for i, channels in enumerate((128, 256, 512))])
        self.register_buffer("scale", torch.ones(3))

    def forward(self, features):
        maps = align([layer(x) for layer, x in zip(self.views, features)])
        early, target, late = [m / self.scale[i] for i, m in enumerate(maps)]
        return self.predict(torch.cat([early, late], dim=1)) - target


@torch.no_grad()
def initialize(net, training):
    # RMS computed once from normal fitting images, shared across all variants.
    for i, (view, pair) in enumerate(zip(net.views, training)):
        activation, gradient = pair.chunk(2, dim=1)
        for scale, source in zip(view.scale.chunk(2, dim=1), (activation, gradient)):
            scale.fill_(source.square().mean().sqrt().item())
        sample = pair[:8]
        a, g = sample.chunk(2, dim=1)
        reference = signed_parts(a * g.mean((2, 3), keepdim=True))
        torch.testing.assert_close(view(sample), reference)
    pooled = []
    for batch in zip(*(x.split(P["feature_batch"]) for x in training)):
        pace()
        pooled.append(align([view(x) for view, x in zip(net.views, batch)]))
    for i, layers in enumerate(zip(*pooled)):
        net.scale[i] = torch.cat(layers).square().mean().sqrt()
    assert net.scale.min() > 0


def fit(mode, seed, training):
    torch.manual_seed(seed)
    model = Detector(mode).cuda()
    initialize(model, training)
    optimizer = torch.optim.Adam(model.parameters(), lr=P["lr"])
    generator = torch.Generator().manual_seed(seed)
    for _ in range(P["steps"]):
        pace()
        idx = torch.randint(len(training[0]), (P["train_batch"],), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        loss = model([x[idx] for x in training]).square().mean()
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def score(models, features):
    result = []
    for batch in zip(*(x.split(P["feature_batch"]) for x in features)):
        pace()
        inputs = [v.cuda() for v in batch]
        values = [model(inputs).square().mean((1, 2, 3)).sqrt() for model in models.values()]
        result.append(torch.stack(values, dim=1).cpu())
    matrix = torch.cat(result).numpy()
    assert np.isfinite(matrix).all()
    return matrix


@torch.no_grad()
def verify(models, calibration):
    # Measure how much of the spatial map changes without changing total mass.
    diff = {}
    for name, model in models.items():
        changes = []
        for pair, layer in zip(calibration, model.views):
            x = pair[:64].cuda()
            a, g = x.chunk(2, dim=1)
            fixed = signed_parts(a * g.mean((2, 3), keepdim=True))
            actual = layer(x)
            torch.testing.assert_close(actual.sum((2, 3)), fixed.sum((2, 3)), rtol=1e-5, atol=1e-5)
            changes.append(float((actual - fixed).abs().sum() / fixed.sum()))
        diff[name] = changes
    return diff


def report(arrays):
    summaries, details = [], []
    for j, name in enumerate(arrays["names"]):
        threshold = arrays["threshold"][j]
        clean = arrays["normal"][:, j]
        wrong = arrays["wrong"]
        values = []
        for tag in d.TAGS:
            adv = arrays[tag][:, j]
            labels = np.r_[np.zeros(len(clean)), np.ones(len(adv))]
            scores = np.r_[clean, adv]
            fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
            row = dict(auc=roc_auc_score(labels, scores), tpr05=tpr[fpr <= P["alpha"]].max(),
                       fixed_tpr=(adv > threshold).mean())
            values.append(row)
            details.append(dict(signal=name, attack=tag, n=len(adv), **row))
        summary = dict(signal=name, threshold=threshold, fixed_fpr=(clean > threshold).mean(),
                       external_fpr=(arrays["external"][:, j] > threshold).mean(),
                       wrong_fp=(clean[wrong] > threshold).sum(), wrong_n=wrong.sum(),
                       **{k: np.mean([r[k] for r in values]) for k in values[0]})
        summaries.append(summary)
        print(name, *(f"{summary[k]:.4f}" for k in ("auc", "tpr05", "fixed_fpr", "fixed_tpr", "external_fpr")))
    for file, rows in (("summary.csv", summaries), ("attacks.csv", details)):
        with (OUT / file).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d.P["thermal"] = P["thermal"]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = classifier(MODEL).cuda().eval().requires_grad_(False)
    _, fitted = capture(net, d.clean("fit"))
    training = [x.cuda() for x in fitted]
    del fitted
    models = {}
    for mode in MODES:
        for seed in P["seeds"]:
            name = f"{mode}_{seed}"
            models[name] = fit(mode, seed, training)
            print("trained", name, flush=True)
    del training
    _, calibration = capture(net, d.clean("cal17"))
    changes = verify(models, calibration)
    cal = score(models, calibration)
    rank = int(np.ceil((len(cal) + 1) * (1 - P["alpha"]))) - 1
    arrays = dict(cal=cal, names=np.array(list(models)), threshold=np.sort(cal, axis=0)[rank])
    state = {name: model.state_dict() for name, model in models.items()}
    torch.save(state, OUT / "heads.part")
    (OUT / "heads.part").replace(OUT / "heads.pt")
    print("calibrated", len(cal), changes["all_7701"], flush=True)
    binding = dict(model=d.inventory(MODEL)[1]["checkpoint_sha256"], manifest=d.P["manifest"])
    prior = d.read_pack(ROOT / P["reference"], binding)
    normal = d.clean("normal")
    for tag in ["normal", "external", *d.TAGS]:
        meta = d.subset(MODEL, tag)
        if tag == "external":
            ids = meta["ids"][meta["fold"] == fold["test"]]
            images = external()
            assert len(ids) == len(images)
        else:
            ids = prior[tag + "_ids"]
            positions = {int(k): i for i, k in enumerate(meta["ids"])}
            take = np.array([positions[int(k)] for k in ids])
            assert (meta["fold"][take] == fold["test"]).all()
            if tag == "normal":
                images = normal[ids]
                arrays["wrong"] = meta["pred"][take] != meta["label"][take]
            else:
                assert meta["success"][take].all()
                images = d.cached(MODEL, tag, normal)[take]
        pred, features = capture(net, images)
        if tag != "external":
            np.testing.assert_array_equal(pred, prior[tag + "_pred"])
        arrays[tag] = score(models, features)
        arrays[tag + "_ids"] = ids
        del features
        print(tag, len(ids), flush=True)
    d.store_pack(OUT / "scores.npz", arrays, dict(
        **binding, protocol=P, code=d.digest(Path(__file__)), reference=d.digest(ROOT / P["reference"]),
        heads=d.digest(OUT / "heads.pt"), relative_map_change=changes,
        max_temperature=pace.maximum, torch=str(torch.__version__)))
    report(arrays)


if __name__ == "__main__":
    main()
