"""Check how much trust should be placed on a disagreeing primary label."""

import numpy as np
import yaml
from scipy.special import log_softmax
from source055 import P, ROOT, OUT, HERE, MODEL, TAGS, arrays
from screen055 import metrics, screen_sets


S = yaml.safe_load((HERE / "scale.yaml").read_text(encoding="utf-8"))


def center(x):
    return x - x.mean(1, keepdims=True)


def score(z, q, scale):
    z, q = z.astype(float), q.astype(float)
    i = np.arange(len(z))
    y = z.argmax(1)
    gap = np.sort(z, axis=1)[:, -2:]
    margin = np.maximum(gap[:, 1] - gap[:, 0], 1e-12)
    origin = np.log(np.maximum(((center(z) - scale * center(q)) ** 2).mean(1), 1e-12))
    prob = log_softmax(q, axis=1)
    nll = -prob[i, y]
    rel = prob.max(1) + nll
    out = {k: origin + w * nll for k, w in S["exponents"].items()}
    out.update(
        mse=origin,
        pid=nll,
        main=-log_softmax(z, axis=1)[i, y],
        support_ratio=origin + rel / 2,
        surprise=origin + np.log1p(nll),
        relative_margin=origin - 2 * np.log(-np.expm1(-margin)),
        mean_gap=origin - np.log(-np.expm1(-margin)) + rel / 2,
    )
    return out


def screen():
    base = OUT / "render" / MODEL
    t = arrays(base / "source" / "fit.npz")
    r = np.linalg.norm(center(t["z"].astype(float))) / np.linalg.norm(
        center(t["linear_z"].astype(float))
    )
    data = {t: arrays(base / "screen" / (t + ".npz")) for t in ("normal", "external", *TAGS)}
    cal, test = screen_sets(data["normal"])
    data["cal"] = data["normal"]
    data = {
        t: {k: v[np.isin(a["scene"], cal if t == "cal" else test)] for k, v in a.items()}
        for t, a in data.items()
    }
    arr = {t: score(a["z"], a["linear_z"], r) for t, a in data.items()}
    df, summary = metrics(arr, data)
    df.to_csv(OUT / "scale.csv", index=False, encoding="utf-8")
    summary.to_csv(OUT / "scale_summary.csv", encoding="utf-8")
    print(float(r))
    print((summary * 100).round(2).to_string())


if __name__ == "__main__":
    screen()
