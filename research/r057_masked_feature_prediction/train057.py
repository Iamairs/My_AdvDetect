"""Train only the context predictor and the independent r043 ridge control."""
import time

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from base057 import T, OUT, S, DEV, source, signature, check, digest, read, write, paced
from blocks057 import Predictor, K, layout, pick
from cache057 import cached

DIR = OUT / "learned"
MODEL = DIR / "predictor.pt"
RIDGE = DIR / "ridge.npz"
RECORD = DIR / "fit.json"


def binding():
    return dict(source=signature("cache057.py", "train057.py"),
                inputs={k: digest(OUT/"learning"/k/"index.json") for k in ("fit", "dev")})


def fit_ridge(fit):
    scaler = StandardScaler().fit(fit["mid"])
    model = Ridge(alpha=T["ridge"]).fit(scaler.transform(fit["mid"]), fit["deep"])
    np.savez(RIDGE, mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_, bias=model.intercept_)
    expected = model.predict(scaler.transform(fit["mid"]))
    with np.load(RIDGE, allow_pickle=False) as head:
        np.testing.assert_allclose(predict_ridge(head, fit["mid"]), expected, rtol=1e-4, atol=1e-5)


def predict_ridge(head, x):
    scaled = x.astype(np.float32, copy=True)
    scaled -= head["mean"]
    scaled /= head["scale"]
    return scaled @ head["coef"].T + head["bias"]


class Data:
    def __init__(self, arrays):
        self.full = torch.from_numpy(arrays["complete"]).to(DEV)
        self.hidden = layout(DEV)[0]
        self.visible = torch.from_numpy(arrays["visible"]).flatten(0, 1)
        self.n = len(self.visible)

    def batch(self, indices):
        x = self.visible[indices].to(DEV)
        i = indices.to(DEV)
        tile = i % K
        y = pick(self.full[i // K], self.hidden[tile])
        return x, tile, y


@torch.no_grad()
def measure(model, data, pace):
    model.eval()
    sums = np.zeros(2)
    for ids in torch.arange(data.n).split(T["batch"]):
        with paced(pace):
            x, loc, y = data.batch(ids)
            pred = model(x, loc).clamp_min(0)
            mean = model.mean[model.hidden[loc]]
            sums += np.array([float((z - y).square().mean()) for z in (pred, mean)]) * len(ids)
    return list(sums / data.n)


def load_fit():
    doc = read(RECORD)
    check(all(doc[k] == v for k, v in binding().items()), "training identity")
    check(digest(MODEL) == doc["network"] and digest(RIDGE) == doc["ridge"], "trained artifacts")
    params = torch.load(MODEL, map_location="cpu", weights_only=True)
    model = Predictor(params["mean"], params["scale"])
    model.load_state_dict(params)
    with np.load(RIDGE, allow_pickle=False) as f:
        ridge = dict(f)
    return model.eval().requires_grad_(False).to(DEV), ridge


def main():
    if RECORD.exists():
        load_fit()
        print("verified trained heads")
        return
    DIR.mkdir(exist_ok=True, parents=True)
    d = source()
    a, b = cached("fit"), cached("dev")
    ix = d.subset("resnet18", "normal")["fold"] == S["fit"]
    check(np.array_equal(a["ids"], np.flatnonzero(ix)), "fit fold")
    check(not set(a["scene"]) & set(b["scene"]), "development overlap")
    fit_ridge(a)
    pace = d.Pace()
    torch.manual_seed(T["seed"])
    rng = torch.Generator().manual_seed(T["seed"])
    train, dev = Data(a), Data(b)
    mean = train.full.mean(0)
    scale = (train.full - mean).square().mean((0, 1)).sqrt().clamp_min(T["scale_floor"])
    net = Predictor(mean.cpu(), scale.cpu()).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], eta_min=T["lr_end"])
    start = time.monotonic()
    history = []
    params = sum(t.numel() for t in net.parameters())
    print("parameters", params, "fit/dev views", train.n, dev.n, flush=True)
    for epoch in range(1, T["epochs"] + 1):
        net.train()
        total = 0.
        for ids in torch.randperm(train.n, generator=rng).split(T["batch"]):
            with paced(pace):
                x, loc, y = train.batch(ids)
                opt.zero_grad(set_to_none=True)
                loss = (net(x, loc) - y).square().mean()
                check(torch.isfinite(loss).item(), "nonfinite fit loss")
                loss.backward()
                opt.step()
                total += loss.item() * len(ids)
        row = dict(epoch=epoch, mse=total/train.n, lr=opt.param_groups[0]["lr"])
        schedule.step()
        if epoch in T["inspect"]:
            row["dev"], row["position"] = measure(net, dev, pace)
        row.update(seconds=time.monotonic()-start, peak_C=pace.maximum, rest=pace.rest)
        history.append(row)
        write(DIR/"progress.json", history)
        print({k: round(v, 7) for k, v in row.items()}, flush=True)
    temp = MODEL.with_suffix(".part")
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, temp)
    temp.replace(MODEL)
    write(RECORD, dict(**binding(), network=digest(MODEL), ridge=digest(RIDGE), params=params,
                       fit=train.n//K, dev=dev.n//K, history=history))
    other, _ = load_fit()
    with torch.no_grad():
        x, loc, _ = dev.batch(torch.arange(T["batch"]))
        torch.testing.assert_close(net.eval()(x, loc), other(x, loc))
    print("saved and verified", MODEL, flush=True)


if __name__ == "__main__":
    main()
