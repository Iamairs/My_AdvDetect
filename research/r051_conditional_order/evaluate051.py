"""Calibrate on other scenes. All methods use the same held-out normals and cached successes."""
import numpy as np
from threadpoolctl import threadpool_limits

from common051 import data, P, Q, E, OUT, TAGS, require, save_table
from scores051 import read_scores, METHODS
from diagnose051 import auc
from evaluate048 import cut
from uncertainty048 import counts, draw_thresholds


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def check(items, fold=None):
    n, cal = items["normal"], items["calibration"]
    require(not set(n["scene"]) & set(cal["scene"]), "calibration overlap")
    fold = P["screen_fold"] if fold is None else fold
    require(fold in (P["screen_fold"], P["held_fold"]) and np.all(n["fold"] == fold),
            "evaluation fold")
    require(np.all(cal["fold"] == P["calibration_fold"]), "calibration")
    for tag in TAGS:
        a = items[tag]
        for field in ("ids", "label", "scene", "fold"):
            require(np.array_equal(n[field], a[field]), tag+" alignment "+field)
        ok = a["success"]
        require((n["historical_pred"][ok] == a["label"][ok]).all(), tag+" initial")
        require((a["historical_pred"][ok] != a["label"][ok]).all(), tag+" cached")


def stats(a, n, tag, key, cuts):
    ok = a["success"]
    high = ok & (a["confidence"] >= E["high_conf"])
    survive = ok & (a["pred"] != a["label"]) & (n["pred"] == n["label"])
    p, neg = a[key][ok], n[key]
    threshold, strict = cuts
    scan, scan1 = [cut(neg, alpha, False) for alpha in E["fpr"]]
    flag = a[key] > threshold
    return dict(tag=tag, method=key, n=len(neg), success=ok.sum(), auc=auc(p, neg),
                alarms=flag[ok].sum(), tpr=mean(flag[ok]), scan5=mean(p > scan),
                alarms1=(p > strict).sum(), tpr1=mean(p > strict), scan1=mean(p > scan1),
                high_n=high.sum(), high_hit=flag[high].sum(), high_tpr=mean(flag[high]),
                survive_n=survive.sum(), survive_hit=flag[survive].sum(), survive_tpr=mean(flag[survive]),
                rising=mean(p > neg[ok]), n_pred_changed=(a["pred"] != a["historical_pred"]).sum(),
                n_success_pred_changed=(a["pred"][ok] != a["historical_pred"][ok]).sum())


def matched(a, controls, tag, keys):
    """Exploratory comparisons only. Give each matched positive equal weight."""
    ok = a["success"]
    for group, c in controls.items():
        diff = abs(a["gap"][ok, None] - c["gap"][None, :])
        pairs = ((a["pred"][ok, None] == c["pred"][None, :]) & (diff <= E["match_gap"]) &
                 (a["scene"][ok, None] != c["scene"][None, :]))
        i, j = np.where(pairs)
        for key in keys:
            p, v = a[key][ok][i], c[key][j]
            win = (p > v) + .5*(p == v)
            def equal_weight(ids):
                n = np.bincount(ids)
                used = n > 0
                return mean(np.bincount(ids, weights=win)[used]/n[used])
            yield dict(tag=tag, method=key, comparison=group, success=ok.sum(), matched=len(np.unique(i)),
                       controls=len(np.unique(j)), pairs=len(i), win=equal_weight(i),
                       by_control=equal_weight(j), mean_gap_delta=mean(diff[i, j]))


def thresholds(cal, key):
    return [cut(cal[key], alpha, True) for alpha in E["fpr"]]


def control_rows(items, keys):
    for key in keys:
        main, strict = thresholds(items["calibration"], key)
        for tag, a in items.items():
            if tag in TAGS or tag.startswith("q8_"):
                continue
            correct = a["pred"] == a["label"]
            for split, group in (("all", np.ones(len(correct), bool)), ("correct", correct),
                                 ("wrong", ~correct)):
                v = a[key][group]
                yield dict(method=key, tag=tag, split=split, n=len(v), alarms=(v > main).sum(),
                           fpr=mean(v > main), alarms1=(v > strict).sum(), fpr1=mean(v > strict),
                           threshold=main, threshold1=strict)


def summarize(items, keys, prefix, fold=None):
    check(items, fold)
    n, cal = items["normal"], items["calibration"]
    cols = ("auc", "tpr", "tpr1", "scan5", "scan1")
    rows, results = [], []
    for key in keys:
        limits = thresholds(cal, key)
        cells = [stats(items[tag], n, tag, key, limits) for tag in TAGS]
        rows.extend(cells)
        overall = {m:mean([v[m] for v in cells]) for m in cols}
        overall.update(method=key, fpr=mean(n[key] > limits[0]), fpr1=mean(n[key] > limits[1]),
                       normal_hits=(n[key] > limits[0]).sum(), threshold=limits[0], threshold1=limits[1],
                       alarm_total=sum(v["alarms"] for v in cells), success_total=sum(v["success"] for v in cells),
                       high_hits=sum(v["high_hit"] for v in cells[:6]),
                       high_n=sum(v["high_n"] for v in cells[:6]))
        overall.update(b4=mean([v["tpr"] for v in cells[:3]]), b8=mean([v["tpr"] for v in cells[3:6]]),
                       cw=cells[-2]["tpr"], df=cells[-1]["tpr"])
        results.append(overall)
    cells = save_table(prefix+"_cells", rows)
    summary = save_table(prefix+"_summary", results).set_index("method")
    save_table(prefix+"_controls", list(control_rows(items, keys)))
    panel_name = "held" if fold == P["held_fold"] else "screen"
    save_table(prefix+"_matched", [row for t in TAGS for row in
               matched(items[t], {panel_name: n, "calibration_diagnostic": cal}, t, keys)])
    print(prefix, "successful", sum(int(items[t]["success"].sum()) for t in TAGS))
    print((100*summary[["auc","tpr","fpr","tpr1","fpr1","b4","b8","cw","df","scan5"]]).round(2))
    return cells, summary


def gate(cells, summary):
    primary = E["primary"]
    full = summary.loc[primary, "tpr"]
    global_pass = full >= E["gate_pooled"] and full - summary.loc["raw_max", "tpr"] >= E["gate_correction"]
    t = cells.pivot(index="tag", columns="method", values="tpr")
    improved = ((t[primary] - t[["a_pos_pred", "b_raw_pred"]].max(axis=1) >= E["gate_condition"]) &
                (t[primary]-t["raw_max"] >= E["gate_correction"]))
    return dict(overall=float(full), contribution=float(full-summary.loc["raw_max", "tpr"]),
                mean_pass=bool(global_pass), by_condition=improved[improved].index.tolist(),
                passed=bool(global_pass or improved.any()))


def samples(a, rng):
    s, ix = np.unique(a["scene"], return_inverse=True)
    m = len(s)
    return ix, rng.multinomial(m, np.full(m, 1/m), size=E["bootstrap"]).astype(np.int32)


def intervals(items, keys, prefix):
    rng = np.random.default_rng(E["seed"])
    n, c = items["normal"], items["calibration"]
    gi, w = samples(n, rng)
    ci, u = samples(c, rng)
    rows = []
    for alpha in E["fpr"]:
        dist = {}
        for key in keys:
            limits = draw_thresholds(c[key], ci, u, alpha)
            results = {}
            for tag in ["normal", *TAGS]:
                a = items[tag]
                use = slice(None) if tag == "normal" else a["success"]
                hit, size = counts(a[key][use], gi[use], w, limits)
                require((size > 0).all(), "bootstrap empty")
                results[tag] = hit/size
            results["average"] = np.mean([results[t] for t in TAGS], axis=0)
            dist[key] = results
        for key, results in dist.items():
            for ref in ("", "raw_max", "raw_winner", "a_pos_pred", "b_raw_pred"):
                if ref == key or (ref and ref not in dist):
                    continue
                for tag, values in results.items():
                    q = values-dist[ref][tag] if ref else values
                    lo, hi = np.quantile(q, [.025, .975])
                    rows.append(dict(alpha=alpha, method=key, tag=tag, reference=ref or "absolute",
                                     lo=lo, hi=hi))
    save_table(prefix+"_intervals", rows)


def main():
    for k in Q["counts"]:
        items = {tag: read_scores(tag, k) for tag in Q["priority"]}
        cells, summary = summarize(items, METHODS, "screen_"+str(k))
        if k == max(Q["counts"]):
            data.write(OUT/"gate.json", gate(cells, summary))
            intervals(items, [E["primary"], *E["directional"], "raw_max", "raw_winner",
                              "a_pos_pred", "b_raw_pred", "gap"], "screen_"+str(k))


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
