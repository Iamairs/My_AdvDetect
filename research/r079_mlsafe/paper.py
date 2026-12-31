"""Supervised ML-SAFE adaptation and controls, plus an isolated clean-only baseline."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common79 import P, OUT, d, networks, pace, evaluate
from research.r079_mlsafe.prepare import training_binding
from profile79 import fit_clean, anomaly
from texture79 import describe

CFG = P["paper"]
PAPER = ("guided", "conv", "cam", "bp", "single", "texture", "moments")


def variant(features, key):
    if key in features:
        return features[key]
    x = features["guided"]
    if key == "single":
        return x[:, 3:4]
    if key == "texture":
        return F.pad(x[:, :, :6], (0, 4))
    if key == "moments":
        return F.pad(x[:, :, 6:], (6, 0))
    raise KeyError(key)


class LeNet(nn.Module):
    """First convolution processes one ten-feature row at a time."""
    def __init__(self, layers):
        super().__init__()
        c1, c2, h1, h2 = CFG["hidden"]
        self.register_buffer("center", torch.zeros(layers, 10))
        self.register_buffer("scale", torch.ones(layers, 10))
        self.body = nn.Sequential(
            nn.Conv2d(1, c1, (1, 10)), nn.ReLU(),
            nn.Conv2d(c1, c2, (3, 1), padding=(1, 0)), nn.ReLU(),
            nn.AvgPool2d((2, 1), ceil_mode=True), nn.Flatten(),
            nn.Linear(c2 * ((layers + 1) // 2), h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 2))

    def forward(self, x):
        logits = self.body(((x - self.center) / self.scale)[:, None])
        return logits[:, 1] - logits[:, 0]


def fit(x, positive, seed):
    torch.manual_seed(seed)
    net = LeNet(x.shape[1]).cuda()
    features = torch.cat([x, positive]).cuda()
    labels = torch.arange(len(features), device="cuda").ge(len(x)).float()
    net.center.copy_(features.mean(0))
    net.scale.copy_(features.std(0, correction=0).clamp_min(1e-10))
    optimizer = torch.optim.Adam(net.parameters(), lr=CFG["lr"])
    rng = torch.Generator().manual_seed(seed)
    for _ in range(CFG["epochs"]):
        for idx in torch.randperm(len(labels), generator=rng).split(CFG["batch"]):
            pace()
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(features[idx]), labels[idx])
            loss.backward()
            optimizer.step()
    net.eval().requires_grad_(False)
    with torch.no_grad():
        train_acc = ((net(features) > 0) == labels.bool()).float().mean().item()
    print("train", seed, round(train_acc, 4), flush=True)
    return net.cpu(), train_acc


def selected(data):
    return {k: torch.from_numpy(data[k]) for k in ("guided", "cam", "conv", "bp")}


def fit_all():
    original = d.read_pack(OUT / "fit_clean.npz", training_binding())
    bounds = {k[7:]: torch.from_numpy(v).cuda() for k, v in original.items() if k.startswith("bounds_")}
    x = selected(original)
    # The normal-only branch is entirely defined before loading supervised examples.
    clean_profiles = {k: fit_clean(variant(x, k), original["pred"], original["label"]) for k in PAPER}
    center = x["guided"].mean(0)
    attacked = d.read_pack(OUT / "fit_supervised.npz", dict(
        **training_binding(), config=CFG, clean=d.digest(OUT / "fit_clean.npz")))
    np.testing.assert_array_equal(attacked["label"], original["label"])
    pos = selected(attacked)
    heads, training = {}, {}
    for key in PAPER:
        print("LeNet", key, flush=True)
        for seed in P["seeds"]:
            label = f"{key}_{seed}"
            heads[label], training[label] = fit(variant(x, key), variant(pos, key), seed)
    return bounds, center, clean_profiles, heads, training


@torch.no_grad()
def predict(data, pred, center, profiles, heads):
    scores = {"explanation": (data["guided"] - center).abs().mean((1, 2)).numpy()}
    for key, profile in profiles.items():
        scores["clean_" + key] = anomaly(variant(data, key), pred, profile)
    for name, head in heads.items():
        scores[name] = head(variant(data, name.rsplit("_", 1)[0])).numpy()
    return scores


def main():
    dest = OUT / "paper"
    dest.mkdir(exist_ok=True, parents=True)
    bounds, center, profiles, heads, training = fit_all()
    state = dict(heads={k: v.state_dict() for k, v in heads.items()}, profiles=profiles,
                 bounds={k: v.cpu() for k, v in bounds.items()}, center=center)
    torch.save(state, dest / "heads.part")
    (dest / "heads.part").replace(dest / "heads.pt")
    models = networks()

    def score(images):
        pred, data = describe(models, images, bounds)
        return pred, predict(data, pred, center, profiles, heads)

    _, cal = score(d.clean("cal17"))
    meta = dict(training_accuracy=training, heads=d.digest(dest / "heads.pt"),
                normal=d.digest(OUT / "fit_clean.npz"), supervised=d.digest(OUT / "fit_supervised.npz"))
    evaluate("paper", cal, score, meta)


if __name__ == "__main__":
    main()
