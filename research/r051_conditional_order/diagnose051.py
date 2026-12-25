"""Read-only, post-score attribution and alternative explanations. Labels only used in reports."""
import argparse
import hashlib

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from common051 import Q, OUT, TAGS, E, data, require, setup, select_images, save_table
from scores051 import read_scores, score_file
from capture051 import load, path
from order051 import trained, predict


def auc(v, w):
    n = len(v)
    return (rankdata(np.r_[v, w])[:n].sum()-n*(n+1)/2)/(n*len(w))


def maximum_edges(delta, weights, tolerance):
    """Independent implementation, using per-edge weighted wins minus weighted losses."""
    n, k, c = delta.shape
    left, right = np.triu_indices(c, 1)
    rows = []
    for u, v in zip(left, right):
        change = delta[:, :, u].astype(float) - delta[:, :, v]
        up = (weights * (change > tolerance)).sum(1)
        down = (weights * (change < -tolerance)).sum(1)
        rows.append((up-down)/np.sqrt(k))
    scores = np.stack(rows, axis=1)
    idx = abs(scores).argmax(1)
    best = scores[np.arange(n), idx]
    ties = (abs(scores) == abs(best[:, None])).sum(1)
    favored = np.where(best > 0, left[idx], right[idx])
    opposed = np.where(best > 0, right[idx], left[idx])
    return abs(best), favored, opposed, ties


def votes_for_edge(delta, favored, opposed, tol):
    i = np.arange(len(favored))
    a = delta[i, :, favored].astype(float)-delta[i, :, opposed]
    return (a > tol).sum(1), (a < -tol).sum(1)


def attribution(tag, a, z, delta, weights, kind, selected, tolerance):
    best, favored, opposed, ties = maximum_edges(delta, weights, tolerance)
    if kind in ("raw", "corrected"):
        np.testing.assert_allclose(best, a[kind+"_max"], rtol=1e-6, atol=1e-6)
    pred, y = a["pred"], a["label"]
    ranks = (-z).argsort(kind="stable").argsort(kind="stable")+1
    up, down = votes_for_edge(delta, favored, opposed, tolerance)
    both = (favored == pred) & (opposed == y)
    top2 = ranks[np.arange(len(y)), y] == 2
    rows = dict(tag=tag, kind=kind, n=int(selected.sum()),
                fav_pred=int(((favored == pred) & selected).sum()),
                opp_true=int(((opposed == y) & selected).sum()),
                both=int((both & selected).sum()),
                both_untied=int((both & selected & (ties == 1)).sum()),
                tied=int(((ties > 1) & selected).sum()),
                true_second=int((top2 & selected).sum()),
                median_true_rank=np.median(ranks[np.arange(len(y)), y][selected]),
                median_up=np.median(up[selected]), median_down=np.median(down[selected]),
                median_up_fraction=np.median((up/np.maximum(up+down, 1))[selected]),
                median_active=np.median((up+down)[selected]),
                median_score=np.median(best[selected]))
    return rows, best


def analyze(tag, normal, model):
    k = max(Q["counts"])
    a = read_scores(tag, k)
    record = load(tag, k)
    z, delta, coords = (record[key] for key in ("z", "delta", "coords"))
    x, ids = select_images(tag, normal)
    require(np.array_equal(record["index"], ids), tag)
    require(data.read(path(tag, k).with_suffix(".json"))["images"] == hashlib.sha256(x).hexdigest(), tag)
    logits, diff = predict(model, x, coords)
    changed = diff != 0
    u = x.reshape(len(x), -1)[:, coords]
    require(np.array_equal(diff, u[:, :, 0]-u[:, :, 1]), "pair pixels")
    sel = a["success"] if tag in TAGS else np.ones(len(x), dtype=bool)
    # Diagnostics only. No change to the original scores or decision rule.
    ordinary = .5 * changed
    cond = expit(np.where(diff > 0, -logits, logits).astype(float)) * changed
    interior = (u.min(2) > 0) & (u.max(2) < 1)
    variants = [("raw", ordinary), ("corrected", cond), ("no_extreme", cond*interior),
                ("raw_no_extreme", ordinary*interior)]
    scores, rows = {}, []
    for kind, w in variants:
        stat, v = attribution(tag, a, z, delta, w, kind, sel, Q["min_logit_diff"])
        scores[kind] = v
        rows.append(stat)
    clean = read_scores("normal", k)
    if tag in TAGS:
        require(np.array_equal(a["ids"], clean["ids"]), "panel ordering")
    comparison = []
    for m in ("corrected_max", "raw_max", "corrected_top2", "corrected_winner", "raw_winner",
              "shuffled_max", "surprise", "drop", "spread", "pref_abs", "black", "gap",
              "a_pos_pred", "b_raw_pred"):
        p, neg = a[m][sel], clean[m]
        comparison.append(dict(tag=tag, method=m, n=int(sel.sum()), auc=auc(p, neg),
                               median=float(np.median(p)), median_normal=float(np.median(neg)),
                               min=float(p.min()), max=float(p.max()),
                               scan5=float((p > np.sort(neg)[-int(len(neg)*E["fpr"][0])-1]).mean())))
    save_table("mechanism/"+tag+"_edges", rows)
    save_table("mechanism/"+tag+"_summary", comparison)
    data.store_pack(OUT/"mechanism"/(tag+".npz"), scores,
                    dict(tag=tag, base=data.digest(score_file(tag, k))))
    print(tag, "n", rows[0]["n"], "raw,corrected match true pair", [r["both"] for r in rows[:2]],
          "AUROC", {v["method"]:round(float(v["auc"]), 4) for v in comparison[:8]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    setup()
    (OUT/"mechanism").mkdir(exist_ok=True)
    clean, model = data.clean("normal"), trained()
    for tag in args.tags or Q["priority"]:
        analyze(tag, clean, model)
