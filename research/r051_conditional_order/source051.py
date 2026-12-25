"""Post hoc only. Does a preferred class pair identify the label better than simple proxies?"""
import numpy as np

from common051 import E, TAGS, data, save_table, require, setup, select_images
from ablate051 import K
from order051 import trained, predict
from capture051 import load
from scores051 import read_scores
from split051 import evidence, strongest
from scipy.special import expit


def source_report(tag, clean, model):
    rec = load(tag, K)
    a = read_scores(tag, K)
    z, delta = rec["z"], rec["delta"]
    x, index = select_images(tag, clean)
    require(np.array_equal(index, rec["index"]), tag)
    h, d = predict(model, x, rec["coords"])
    weights = expit(-np.sign(d)*h.astype(float))*(d != 0)
    order = (-z).argsort(kind="stable")
    winner, second, last = order[:, 0], order[:, 1], order[:, -1]
    row = np.arange(len(winner))
    label = a["label"]
    y_rank = order.argsort(axis=1)[row, label] + 1
    votes = evidence(delta, weights, slice(None))
    u, v, _ = strongest(votes)
    raw = evidence(delta, .5*(d != 0), slice(None))
    ur, vr, _ = strongest(raw)
    avg = delta.mean(axis=1, dtype=float)
    avg_diff = avg[:, :, None]-avg[:, None, :]
    ua, va, _ = strongest(avg_diff)
    winner_opp = votes[row, winner].copy()
    winner_opp[row, winner] = -np.inf
    choices = {"runner_up": (winner, second), "lowest_logit": (winner, last),
               "mean_drop": (ua, va), "raw_max": (ur, vr), "corrected_max": (u, v),
               "corrected_winner": (winner, winner_opp.argmax(1))}
    sel = a["success"] & (winner != label)
    # Denominators for source-label checks exclude historical successes that now predict correctly.
    subsets = {"still_wrong":sel, "rank_3_or_lower":sel & (y_rank >= 3),
               "high_confidence":sel & (a["confidence"] >= E["high_conf"])}
    rows = []
    for name, subset in subsets.items():
        for key, (f, o) in choices.items():
            rows.append(dict(tag=tag, subset=name, method=key, n=int(subset.sum()),
                             both=int((subset & (f == winner) & (o == label)).sum()),
                             source=int((subset & (o == label)).sum()),
                             favors_prediction=int((subset & (f == winner)).sum())))
    print(tag, "label outside top two", {r["method"]:(r["source"],r["n"]) for r in rows
          if r["subset"]=="rank_3_or_lower"}, flush=True)
    return rows


if __name__ == "__main__":
    setup()
    model = trained()
    normal = data.clean("normal")
    save_table("source_labels", [r for tag in TAGS for r in source_report(tag, normal, model)])
