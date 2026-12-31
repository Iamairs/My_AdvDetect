"""Comparison on identical denominators. Use fixed thresholds and ROC points separately."""
import csv
from model82 import (HERE, OUT, P, S, digest, read, write, np, check, indices, locked)

DEST = OUT/"pixel"


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    par = locked()
    registry = read(OUT/"evaluation.json")
    net, meta = read(DEST/"lock.json"), read(DEST/"evaluation.json")
    check(meta["linear"]==digest(OUT/"evaluation.json") and
          meta["lock"]==digest(DEST/"lock.json") and meta["scores"]==digest(DEST/"scores.npz"),
          "evaluation mismatch")
    check(registry["lock"] == net["linear"] == digest(OUT/"lock.json"), "fit mismatch")
    check(registry["code"] == digest(HERE/"evaluate82.py") and
          meta["code"] == digest(HERE/"pixel_eval82.py"), "source changed")
    for name, sha in net["code"].items():
        check(digest(HERE/name)==sha, name)
    for name, sha in net["files"].items():
        check(digest(DEST/name)==sha, name)
    methods = P["scores"] + net["scores"]
    cuts = np.r_[par["cut"], net["cut"]]
    packs = {}
    with np.load(DEST/"scores.npz", allow_pickle=False) as px:
        for name, cfg in registry["groups"].items():
            path = OUT/"scores"/(name+".npz")
            check(digest(path)==cfg["scores"], name)
            with np.load(path, allow_pickle=False) as a:
                np.testing.assert_array_equal(px[name+"_ids"], a["ids"])
                x = {k:a[k] for k in ("ids", "label", "pred", "scene")}
                x["values"] = np.c_[a["values"], px[name]]
                check(len(x["values"])==cfg["count"] and np.isfinite(x["values"]).all(), name)
                packs[name] = x
    return methods, cuts, packs


def auc(neg, pos):
    v = np.sort(neg)
    counts = np.searchsorted(v, pos, side="left") + np.searchsorted(v, pos, side="right")
    return float(counts.mean() / (2 * len(v)))


def panels():
    return [(P["model"], tag, tag) for tag in P["direct"]] + [
        (source, tag, source+"__"+tag) for source in P["sources"] for tag in P["transfer_conditions"]]


def summary_groups():
    return [(P["model"], "eight", P["direct"]), (P["model"], "primary", P["primary"])] + [
        (src,"six",P["transfer_conditions"]) for src in [P["model"], *P["sources"]]]


def main():
    names, cuts, packs = collect()
    neg, ext = packs["normal"], packs["external"]
    base, out = neg["values"], ext["values"]
    wrong = neg["label"] != neg["pred"]
    xwrong = ext["label"] != ext["pred"]
    limits = indices(base, S["alpha"])
    groups = {"normal":base, "correct":base[~wrong], "natural":base[wrong],
              "external":out, "external_correct":out[~xwrong], "external_natural":out[xwrong]}
    rows, normal, details, summary = [], [], [], []
    positions = {v:i for i, v in enumerate(neg["ids"])}
    check(set(packs) == {"normal", "external"} | {k for _, _, k in panels()}, "scope")
    for j, method in enumerate(names):
        has_zero = "difference" in method
        for key, tab in groups.items():
            v = tab[:, j]
            for rule, line in [("cal17", cuts[j]), ("test_roc5", limits[j]),
                               *(([("zero", P["zero_cut"])]) if has_zero else [])]:
                normal.append(dict(method=method, group=key, rule=rule, cut=line, n=len(v),
                                   n_fp=int(sum(v>line)), fpr=np.mean(v>line),
                                   median=np.median(v), p95=np.percentile(v,95)))
        for src, tag, key in panels():
            pack = packs[key]
            sid = [positions[i] for i in pack["ids"]]
            np.testing.assert_array_equal(neg["label"][sid], pack["label"])
            np.testing.assert_array_equal(neg["scene"][sid], pack["scene"])
            check(not wrong[sid].any() and (pack["pred"]!=pack["label"]).all(), key)
            v, orig = pack["values"][:, j], base[sid,j]
            hit = v > limits[j]
            fixed = v > cuts[j]
            rows.append(dict(method=method, source=src, attack=tag, n=len(v), n_clean=len(base),
                             auroc=auc(base[:,j], v), tpr5=hit.mean(), tp5=int(hit.sum()),
                             fp5=int(sum(base[:,j]>limits[j])), cut5=limits[j],
                             fixed_tpr=fixed.mean(), fixed_tp=int(fixed.sum()), fixed_cut=cuts[j],
                             fixed_fpr=np.mean(base[:,j]>cuts[j]), fixed_fp=int(sum(base[:,j]>cuts[j])),
                             zero_tpr=np.mean(v>0) if has_zero else "",
                             zero_tp=int(sum(v>0)) if has_zero else "",
                             zero_fpr=np.mean(base[:,j]>0) if has_zero else ""))
            details.append(dict(method=method, source=src, attack=tag, n=len(v),
                                raised=int(sum(v>orig)), fraction_raised=np.mean(v>orig),
                                median_delta=np.median(v-orig), median_clean=np.median(orig),
                                median_attack=np.median(v), auc_vs_natural=auc(base[wrong,j],v),
                                auc_vs_correct=auc(base[~wrong,j],v),
                                only_test_alarm=int(sum(hit & (orig<=limits[j]))),
                                both_alarm=int(sum(hit & (orig>limits[j])))))
        for src, group, conditions in summary_groups():
            rr = [row for row in rows if row["method"]==method and row["source"]==src
                  and row["attack"] in conditions]
            check(len(rr)==len(conditions), "missing condition")
            means = {k:np.mean([r[k] for r in rr]) for k in ("auroc","tpr5","fixed_tpr")}
            summary.append(dict(method=method, source=src, conditions=group, count=len(rr),
                                n=sum(r["n"] for r in rr), **means, fixed_fpr=rr[0]["fixed_fpr"],
                                external_fpr=np.mean(out[:,j]>cuts[j]),
                                natural_fpr=np.mean(base[wrong,j]>cuts[j]),
                                zero_tpr=np.mean([r["zero_tpr"] for r in rr]) if has_zero else "",
                                zero_fpr=rr[0]["zero_fpr"]))
            if method in ("difference","log_difference","md_signed") or group=="eight":
                print(method,src,group,summary[-1]["n"],"AUROC / TPR5 / cal TPR / cal FPR",
                      *(f"{100*summary[-1][k]:.2f}" for k in ("auroc","tpr5","fixed_tpr","fixed_fpr")))
    for label, table in [("metrics.csv",rows),("normal.csv",normal),("summary.csv",summary),
                         ("paired.csv",details)]:
        save(label, table)
    write(OUT/"report.json",dict(code=digest(HERE/"report82.py"), pixel=digest(DEST/"evaluation.json"),
          files={name:digest(OUT/name) for name in ("metrics.csv","normal.csv","summary.csv","paired.csv")}))


if __name__=="__main__":
    main()
