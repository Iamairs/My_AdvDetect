"""Normal-only learning of saliency texture representations with shared evaluation."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common79 import P, OUT, d, networks, evaluate, pace
from maps79 import extract, cam
from profile79 import fit_clean, anomaly

CFG = P["normal"]
CHANNELS = (64, 64, 128, 256, 512)
PROJECTED = ("weighted", "joint", "activation")


def measure(models, batch):
    pred, pairs, bp = extract(models, batch)
    heatmap = cam(pairs, bp.shape[-2:])
    inputs = {"guided_cam": heatmap * bp, "cam": heatmap}
    inputs["activation"] = [a for a, _ in pairs]
    inputs["gradient"] = [g for _, g in pairs]
    inputs["weighted"] = [a * g.mean((2, 3), keepdim=True) for a, g in pairs]
    return pred, inputs


def normalize(inputs, scales):
    for mode in ("guided_cam", "cam"):
        inputs[mode] = inputs[mode] / scales[mode][None, :, None, None]
    for mode in ("weighted", "activation", "gradient"):
        inputs[mode] = [x / scales[mode][i] for i, x in enumerate(inputs[mode])]
    inputs["joint"] = [torch.cat([a, g], 1) for a, g in zip(inputs["activation"], inputs["gradient"])]
    return inputs


def estimate_scales(models, x):
    # Each type of signal uses a single training-only RMS per layer, across all examples.
    totals = {}
    for batch in x.split(P["feature_batch"]):
        pace()
        _, inputs = measure(models, batch)
        for name, data in inputs.items():
            if torch.is_tensor(data):
                energy = data.square().mean((0, 2, 3))
            else:
                energy = torch.stack([v.square().mean() for v in data])
            totals[name] = totals.get(name, 0) + len(batch) * energy.double()
    result = {key: (val / len(x)).sqrt().float() for key, val in totals.items()}
    assert all(torch.isfinite(v).all() and v.min() > 0 for v in result.values())
    return result


class TextureCNN(nn.Module):
    """Five spatial maps in, pooled mean and standard deviation of local filters out."""
    def __init__(self, mode, num_classes):
        super().__init__()
        self.mode = mode
        a, b, c = CFG["channels"]
        self.texture = nn.Sequential(
            nn.Conv2d(len(P["layers"]), a, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(a), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(b), nn.GELU(),
            nn.Conv2d(b, c, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c), nn.GELU())
        self.classifier = nn.Linear(2*c, num_classes)
        self.projections = nn.ModuleList()
        if mode in PROJECTED:
            width = CFG["projection"]
            for channels in CHANNELS:
                n_in = 2 * channels if mode == "joint" else channels
                self.projections.append(nn.Sequential(
                    nn.Conv2d(n_in, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1)))

    def forward(self, inputs):
        maps = inputs[self.mode]
        if self.projections:
            size = inputs["guided_cam"].shape[-2:]
            maps = torch.cat([F.interpolate(layer(x), size=size, mode="bilinear", align_corners=False)
                              for layer, x in zip(self.projections, maps, strict=True)], 1)
        filters = self.texture(maps).flatten(2)
        descriptor = torch.cat([filters.mean(2), filters.std(2, correction=0)], 1)
        return self.classifier(descriptor), descriptor


def train(models, images, labels, scales):
    heads, optimizers = {}, {}
    for mode in CFG["modes"]:
        for seed in P["seeds"]:
            torch.manual_seed(seed)
            name = f"{mode}_{seed}"
            head = TextureCNN(mode, len(models[0].classes)).cuda()
            heads[name] = head
            optimizers[name] = torch.optim.Adam(head.parameters(), lr=CFG["lr"])
    # Share frozen features and batch order across detectors. Only network initialisation varies.
    generator = torch.Generator().manual_seed(P["seeds"][0])
    history = []
    for epoch in range(CFG["epochs"]):
        correct = torch.zeros(len(heads), device="cuda", dtype=torch.long)
        for ids in torch.randperm(len(images), generator=generator).split(CFG["batch"]):
            pace()
            _, inputs = measure(models, images[ids])
            normalize(inputs, scales)
            target = labels[ids].cuda()
            for i, (name, head) in enumerate(heads.items()):
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                logits, _ = head(inputs)
                loss = F.cross_entropy(logits, target)
                loss.backward()
                optimizer.step()
                correct[i] += (logits.detach().argmax(1) == target).sum()
            del inputs
        rates = (correct.cpu().float() / len(images)).tolist()
        history.append(dict(zip(heads, rates)))
        print("epoch", epoch + 1, "train acc", np.round(rates, 3).tolist(), flush=True)
    for head in heads.values():
        head.eval().requires_grad_(False)
    return heads, history


def embeddings(models, images, heads, scales):
    features = {name: [] for name in heads}
    predictions, aux = [], []
    for batch in images.split(P["feature_batch"]):
        pace()
        pred, inputs = measure(models, batch)
        normalize(inputs, scales)
        predictions.append(pred.cpu())
        with torch.no_grad():
            labels = []
            for name, head in heads.items():
                logits, feature = head(inputs)
                features[name].append(feature.cpu())
                labels.append(logits.argmax(1))
            aux.append(torch.stack(labels, dim=1).cpu())
        del inputs
    return torch.cat(predictions).numpy(), {k: torch.cat(v) for k, v in features.items()}, torch.cat(aux)


def main():
    dest = OUT / "normal"
    dest.mkdir(exist_ok=True, parents=True)
    models = networks()
    x = torch.from_numpy(d.clean("fit"))
    y = torch.from_numpy(d.labels("fit")).long()
    scales = estimate_scales(models, x)
    print("training RMS", {k: v.tolist() for k, v in scales.items()}, flush=True)
    heads, history = train(models, x, y, scales)
    pred, values, _ = embeddings(models, x, heads, scales)
    profiles = {k: fit_clean(v, pred, y) for k, v in values.items()}
    state = dict(heads={k: v.state_dict() for k, v in heads.items()}, profiles=profiles,
                 scales={k: v.cpu() for k, v in scales.items()})
    torch.save(state, dest / "heads.part")
    (dest / "heads.part").replace(dest / "heads.pt")
    cal_pred, cal_features, aux = embeddings(models, torch.from_numpy(d.clean("cal17")), heads, scales)
    cal = {k: anomaly(v, cal_pred, profiles[k]) for k, v in cal_features.items()}
    accuracy = (aux == torch.from_numpy(d.labels("cal17"))[:, None]).float().mean(0)
    meta = dict(history=history, heads=d.digest(dest / "heads.pt"),
                clean_calibration_accuracy=dict(zip(heads, accuracy.tolist())))

    def score(images):
        pred, features, _ = embeddings(models, torch.from_numpy(images), heads, scales)
        return pred, {k: anomaly(v, pred, profiles[k]) for k, v in features.items()}

    evaluate("normal", cal, score, meta)


if __name__ == "__main__":
    main()
