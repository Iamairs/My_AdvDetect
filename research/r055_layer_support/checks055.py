"""Reuse old four-way local permutations as auxiliary views. No image generation."""

import numpy as np
from scipy.special import softmax, log_softmax
from source055 import Archive, BASE, arrays, verified, TAGS, OUT
from screen055 import metrics, screen_sets, competitor


def consensus(z, other):
    y = z.argmax(1)
    i = np.arange(len(z))
    p = softmax(other, axis=-1)
    current = softmax(z, axis=-1)[i, y]
    held = p[i, :, y].mean(axis=1)
    avg = other.mean(1)
    left = avg[i, y] - competitor(avg, y).max(1)
    right = z[i, y] - competitor(z, y).max(1)
    return {
        "support": 1 - held,
        "support_logit": -log_softmax(avg, axis=-1)[i, y],
        "drop": current - held,
        "gap_loss": right - left,
        "distance": ((avg - z) ** 2).mean(1),
        "vote": (other.argmax(2) != y[:, None]).mean(1),
    }


def run():
    arc = Archive()
    cal, test = screen_sets(arc.rows["normal"])
    score, ids = {}, {}
    for name in ["cal", "normal", "external", *TAGS]:
        role = "normal" if name == "cal" else name
        sel = np.isin(arc.rows[role]["scene"], cal if name == "cal" else test)
        x, ids[name] = arc.load(role, sel)
        old = arrays(verified(BASE / (role + ".npz"), arc.meta["tags"][role]["sha"]))
        score[name] = {}
        for key, t in [("shuffle", slice(1, 5)), ("random", slice(5, 9))]:
            y = consensus(x["z"], old["other"][sel, t].astype(float))
            score[name].update({key + "_" + k: v for k, v in y.items()})
    df, summary = metrics(score, ids)
    df.to_csv(OUT / "views.csv", index=False, encoding="utf-8")
    summary.to_csv(OUT / "views_summary.csv", encoding="utf-8")
    print((100 * summary).round(2).to_string())


if __name__ == "__main__":
    run()
