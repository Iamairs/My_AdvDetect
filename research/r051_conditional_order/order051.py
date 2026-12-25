"""A local Bernoulli model. The order of the tested pair is never an input."""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common051 import P, T, Q, OUT, data, hashes, require, setup, save_table
from capture051 import pairs

SOURCE = hashes("order051.py", "capture051.py")
FILE = OUT / "order_model.npz"


def offsets(radius, side):
    rows = torch.arange(-radius, radius + 1)[:, None]
    cols = torch.arange(-radius, radius + 2)[None, :]
    return torch.stack([(rows * side + cols).flatten(), (cols * side + rows).flatten()])


def features(images, ids, coords, table):
    """Rotate vertical pairs by transposition. Pool the two observed values symmetrically."""
    side = images.shape[-1]
    a, b = coords.unbind(1)
    vertical = (b - a == side).long()
    ix = ids * (side * side) + a
    patch = images.reshape(-1)[ix[:, None] + table[vertical]]
    j = patch.shape[1] // 2 - 1
    diff = patch[:, j] - patch[:, j+1]
    middle = (patch[:, j] + patch[:, j+1]) * 0.5
    patch[:, j] = middle
    patch[:, j+1] = middle
    sd, mu = torch.std_mean(patch, dim=1, correction=0)
    scale = (sd + T["scale_floor_255"]/255)
    patch = (patch - mu[:, None]) / scale[:, None]
    aux = torch.stack([torch.log1p(diff.abs()/scale), vertical.float(),
                       torch.log1p(255*mu), torch.log1p(255*sd)], dim=-1)
    return torch.cat([patch, aux], dim=1), diff


def network():
    r, h = T["radius"], T["width"]
    return nn.Sequential(nn.Linear((2*r+1)*(2*r+2)+4, h), nn.SiLU(),
                         nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1), nn.Flatten(0))


def fit_meta():
    return dict(source=SOURCE, manifest=data.P["manifest"], split=data.P["source"])


def trained():
    model = network()
    weights = data.read_pack(FILE, fit_meta())
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def predict(model, x, coords):
    images = torch.as_tensor(x)
    coords = torch.as_tensor(coords)
    step = max(1, T["batch"] // len(coords))
    table = offsets(T["radius"], Q["side"])
    pred, diff = [], []
    for block in images.split(step):
        ids = torch.arange(len(block)).repeat_interleave(len(coords))
        f, d = features(block, ids, coords.repeat(len(block), 1), table)
        pred.append(model(f).reshape(len(block), -1))
        diff.append(d.reshape(len(block), -1))
    return torch.cat(pred).numpy(), torch.cat(diff).numpy()


def calibration(logits, diffs):
    valid = diffs != 0
    z = logits[valid].astype(float)
    y = (diffs[valid] > 0).astype(float)
    probs = 1 / (1 + np.exp(-z))
    stats = dict(count=int(len(z)), ties=int((~valid).sum()), positive=float(y.mean()),
                 loss=float(np.logaddexp(0, z*(1-2*y)).mean()),
                 accuracy=float(((z > 0) == y).mean()), brier=float(((probs-y)**2).mean()))
    edges = np.linspace(0, 1, T["bins"]+1)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        use = (probs >= lo) & ((probs < hi) | (hi == 1))
        if use.any():
            rows.append(dict(bin=i, n=int(use.sum()), predicted=float(probs[use].mean()),
                             observed=float(y[use].mean())))
    stats["ece"] = sum(a["n"] * abs(a["observed"]-a["predicted"]) for a in rows)/len(z)
    return stats, rows


def train():
    setup()
    require(Q["border"] > T["radius"], "context extends past image")
    torch.manual_seed(T["seed"])
    rng = torch.Generator().manual_seed(T["seed"]+1)
    x = torch.from_numpy(data.clean("fit"))
    dev = data.clean("dev")
    require(len(x) == P["n_fit"] and len(dev) == P["n_dev"], "source counts")
    require(not {r["parent_scene"] for r in data.records()["fit"]} &
            {r["parent_scene"] for r in data.records()["dev"]}, "development leakage")
    side, border = Q["side"], Q["border"]
    table = offsets(T["radius"], side)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T["steps"], eta_min=T["final_lr"])
    history = []
    tic = time.perf_counter()
    total, n = 0., 0
    for i in range(1, T["steps"]+1):
        ids = torch.randint(len(x), (T["batch"],), generator=rng)
        y, z = torch.randint(border, side-border-1, (2, T["batch"]), generator=rng)
        a = y*side + z
        b = a + 1 + (side-1)*torch.randint(2, (T["batch"],), generator=rng)
        f, d = features(x, ids, torch.stack([a, b], dim=1), table)
        active = d != 0
        loss = F.binary_cross_entropy_with_logits(model(f[active]), (d[active] > 0).float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        n += int(active.sum())
        total += float(loss)*int(active.sum())
        if i % T["log_interval"] == 0 or i == T["steps"]:
            row = dict(step=i, n=n, train_loss=total/n, elapsed=time.perf_counter()-tic)
            print(row, flush=True)
            history.append(row)
            total, n = 0., 0
    coord = pairs(T["seed"], T["dev_pairs"], side, border)
    logits, d = predict(model.eval(), dev, coord)
    stats, bins = calibration(logits, d)
    print("dev", stats, flush=True)
    save_table("train", history)
    save_table("dev_reliability", bins)
    data.store_pack(FILE, {k: v.cpu().numpy() for k, v in model.state_dict().items()},
                    dict(fit_meta(), performance=stats, python_device="cpu",
                         fit_n=len(x), dev_n=len(dev), history=history))


if __name__ == "__main__":
    train()
