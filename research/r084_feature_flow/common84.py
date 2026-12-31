"""One residual block. All tensors are extracted from the frozen classifier on a single image."""
import csv
import hashlib
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
for filename, sha in P["bind"].items():
    if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != sha:
        raise ValueError(filename)
sys.path[:0] = [str(HERE.parent / d) for d in ("r083_predictive_coding", "r058_context_prediction")]
import common83 as prev
from common83 import old, archive, check, digest, read, write, np, torch, nn, S, calibrate, indices

T, C = P["train"], P["inference"]
W = P["feature"]["width"]
TIMES = np.asarray(C["times"], dtype=float)
CONTROLS = prev.P["controls"]
torch.set_num_threads(T["threads"])


def signature(*extra):
    return {k: digest(HERE / k) for k in ("protocol.yaml", "common84.py", "fit84.py", *extra)}


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def early(tag, inv, ids=None):
    path = archive.ARCHIVE / "frozen" / (tag + ".npz")
    check(digest(path) == inv["groups"][tag]["sha256"], tag)
    with np.load(path, allow_pickle=False) as data:
        if ids is None:
            check(tag in prev.SOURCE, tag)
            return data["early"]
        idx = {k: j for j, k in enumerate(data["ids"])}
        check(len(idx) == len(data["ids"]), tag)
        loc = np.array([idx[i] for i in ids])
        np.testing.assert_array_equal(ids, data["ids"][loc])
        return data["early"][loc]


def endpoints(pack):
    a, b = [pack[k].astype(np.float64) for k in ("early", "deep")]
    check(a.shape == b.shape == (len(a), W) and np.isfinite(a+b).all() and
          min(a.min(), b.min()) >= 0., "invalid features")
    return a, b


def normal_sets():
    inv = archive.inventory()
    data, head, scenes = prev.normal_sets()
    for tag, x in data.items():
        x["early"] = early(tag, inv)
        endpoints(x)
    return data, head, scenes


def interpolation(x, v, time):
    return x + time * v


class Velocity(nn.Module):
    """Time modulates each hidden channel. No endpoint is separately supplied."""
    def __init__(self):
        super().__init__()
        h = T["hidden"]
        self.input_layer = nn.Linear(W, h)
        self.condition = nn.Sequential(nn.Linear(1, T["time_width"]), nn.SiLU(),
                                       nn.Linear(T["time_width"], h * 2))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(h, W))

    def forward(self, x, t):
        gain, offset = self.condition(t * 2 - 1).chunk(2, dim=-1)
        return self.out(self.input_layer(x) * (1. + gain) + offset)


def norm_state(x, params):
    return (x - params["center"]) / params["scale"]


def fit_baselines(rows, head, scenes):
    a, b = endpoints(rows)
    v = b - a
    both = np.vstack((a, b))
    par = dict(center=both.mean(0), scale=both.std(0, ddof=1), v_mean=v.mean(0),
               b_mean=b.mean(0), source_scenes=np.asarray(scenes), weight=head["weight"].astype(float),
               bias=head["bias"].astype(float))
    check(min(par["scale"]) > 0, "zero scale")
    # Fit a separate linear velocity regression at each time, and an ordinary endpoint predictor.
    for i, t in enumerate(TIMES):
        state = interpolation(a, v, t)
        par[f"m{i}"] = state.mean(0)
        par[f"s{i}"] = state.std(0, ddof=1)
        x = (state - par[f"m{i}"]) / par[f"s{i}"]
        fit = np.linalg.solve(x.T @ x + T["ridge"] * np.eye(W), x.T)
        par[f"r{i}"] = fit @ (v - par["v_mean"])
        if i == 0:
            par["direct"] = fit @ (b - par["b_mean"])
    for key in ("early", "deep", "signed"):
        stats = archive.md_fit(rows[key], rows["label"])
        for name, arr in zip(("mu", "sd", "means", "inv"), stats):
            par[key + "_" + name] = arr
    return par


def trained():
    rec = read(OUT / "fit.json")
    check(rec["code"] == signature(), "fit code changed")
    for name, sha in rec["files"].items():
        check(digest(OUT / name) == sha, name)
    nets = {}
    for key in T["variants"]:
        net = Velocity()
        net.load_state_dict(torch.load(OUT / (key + ".pt"), weights_only=True, map_location="cpu"))
        nets[key] = net.eval().requires_grad_(False).double()
    with np.load(OUT / "params.npz", allow_pickle=False) as p:
        return nets, dict(p), rec
