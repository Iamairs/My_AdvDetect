"""Compare frozen single-image scores. Calibration scenes never supply fitting targets."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from base057 import TAGS, P, OUT, EVAL, S, INFO, check, write, digest
from score057 import METHODS, SPATIAL, GROUPS, load, path
from readout056 import threshold, scan

REPORT = OUT / "report"
FAMILIES = {"eight": TAGS, "six": TAGS[:6], "small": TAGS[:3], "large": TAGS[3:6],
            "five": TAGS[3:], "pair": TAGS[-2:]}


def save(name, rows):
    REPORT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / (name+".csv"), index=False, encoding="utf-8", float_format="%.12g")
    return df


def read_groups():
    data = {tag: load(tag) for tag in GROUPS}
    n = data["normal"]
    for tag, a in data.items():
        j = a["fold"] == S["test"]
        check(len(np.unique(a["ids"])) == len(j), tag)
        if tag != "normal":
            check(j.all(), "non-test samples")
        if tag == "external":
            check(j.sum() == S["external"], "unseen count")
        else:
            for key in ["label", "scene", "fold"]:
                check(np.array_equal(n[key][a["ids"]], a[key]), (tag, key))
        check(set(a["scene"][j]) <= set(n["scene"][n["fold"] == S["test"]]), tag)
        if tag in TAGS:
            check(a["success"].sum() == P["success"][TAGS.index(tag)], tag)
            check((n["pred"][a["ids"][a["success"]]] == a["label"][a["success"]]).all(), tag)
            check((a["label"][a["success"]] != a["pred"][a["success"]]).all(), tag)
        for key in METHODS:
            check(np.isfinite(a[key]).all() and len(a[key]) == len(j), key)
    return data


def auc(pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos,neg])


def selected(a, tag):
    keep = a["fold"] == S["test"]
    if tag in TAGS:
        keep &= a["success"]
    return keep


def summarize(data, alpha, methods=METHODS):
    n = data["normal"]
    cal, test = n["fold"] == S["calibration"], selected(n, "normal")
    wrong = test & (n["label"] != n["pred"])
    check(wrong.sum() == S["wrong"], "natural error count")
    rows, per_method, controls = [], [], []
    for method in methods:
        z = n[method]
        cut = threshold(z[cal], alpha)
        scan_cut = scan(z[test], alpha)
        stats = dict(method=method, alpha=alpha, threshold=cut, cal_n=int(cal.sum()),
                     cal_fp=int((z[cal] > cut).sum()), n_clean=int(test.sum()),
                     fp=int((z[test] > cut).sum()), fpr=(z[test] > cut).mean(),
                     wrong_n=int(wrong.sum()), wrong_fp=int((z[wrong] > cut).sum()),
                     scan_cut=scan_cut, scan_fp=int((z[test] > scan_cut).sum()),
                     scan_wrong_fp=int((z[wrong] > scan_cut).sum()))
        for tag in P["controls"]:
            a = data[tag]
            v = a[method]
            for part, mask in [("all", np.ones(len(v), bool)), ("correct", a["pred"] == a["label"])]:
                rowsel = mask & selected(a, tag)
                if tag != "external" and part != "all":
                    continue
                controls.append(dict(method=method, alpha=alpha, tag=tag, part=part,
                                     n=rowsel.sum(), fp=(v[rowsel]>cut).sum(),
                                     rate=(v[rowsel]>cut).mean(), scan_fp=(v[rowsel]>scan_cut).sum()))
            stats[tag+"_fp"] = int((v > cut).sum())
            stats["scan_"+tag+"_fp"] = int((v > scan_cut).sum())
        per_method.append(stats)
        for tag in TAGS:
            a = data[tag]
            pos = a[method][selected(a, tag)]
            ids = a["ids"]
            v = z[ids]
            w = v[wrong[ids]]
            rows.append(dict(method=method, alpha=alpha, tag=tag, n=len(pos),
                             tp=int((pos>cut).sum()), tpr=(pos>cut).mean(), neg_n=len(v),
                             auc=auc(pos, v), wrong_n=len(w), wrong_auc=auc(pos, w),
                             scan_tp=int((pos>scan_cut).sum()), scan_tpr=(pos>scan_cut).mean(),
                             fpr=stats["fpr"], scan_fp=stats["scan_fp"]))
    return rows, per_method, controls


def summarize_families(detail, stats):
    rows = []
    for (method, alpha), group in detail.groupby(["method","alpha"], sort=False):
        for family, tags in FAMILIES.items():
            v = group[group.tag.isin(tags)]
            check(len(v) == len(tags), family)
            rows.append(dict(method=method, alpha=alpha, family=family, auc=v.auc.mean(),
                             wrong_auc=v.wrong_auc.mean(), n=v.n.sum(), tp=v.tp.sum(),
                             tpr=v.tpr.mean(), scan_tpr=v.scan_tpr.mean()))
    return pd.DataFrame(rows).merge(stats, on=["alpha","method"], validate="many_to_one")


def diagnose(data, stats):
    base = stats[stats.alpha==EVAL["alpha"]].set_index("method").threshold.to_dict()
    rows = []
    for tag, a in data.items():
        j = selected(a, tag)
        assembled = a["assembled"].argmax(1) == a["label"]
        any_correct = (a["z_replace"].argmax(2) == a["label"][:, None]).any(1)
        stable = (a["z_replace"].argmax(2) == a["pred"][:, None]).all(1)
        states = {"all":j, "none_correct":j & ~any_correct, "same_top":j & stable,
                  "assembled_wrong":j & ~assembled}
        for group, ix in states.items():
            if not ix.any():
                continue
            rec = dict(tag=tag, group=group, n=ix.sum(),
                       original_correct=(a["pred"][ix] == a["label"][ix]).sum(),
                       assembled_correct=assembled[ix].sum(), any_correct=any_correct[ix].sum(),
                       never_changed=stable[ix].sum(), error=a["error"][ix].mean(),
                       mean_error=a["mean_error"][ix].mean(),
                       masked_error=a["masked_error"][ix].mean())
            for key in EVAL["methods"] + ["mean_replace","masked_replace"]:
                rec[key+"_tp"] = int((a[key][ix] > base[key]).sum())
            rows.append(rec)
    return rows


def pair_counts(data, stats):
    rows = []
    for method in EVAL["interest"]:
        for control in EVAL["reference"]:
            for c in ["threshold", "scan_cut"]:
                cut = stats[stats.alpha==EVAL["alpha"]].set_index("method")[c].to_dict()
                for tag, a in data.items():
                    j = selected(a, tag)
                    main = a[method][j] > cut[method]
                    other = a[control][j] > cut[control]
                    rows.append(dict(method=method, reference=control, cutoff=c, tag=tag, n=j.sum(),
                                     both=(main&other).sum(), added=(main&~other).sum(),
                                     lost=(~main&other).sum(), neither=(~main&~other).sum()))
    return rows


def by_vehicle(data, stats):
    rows = []
    for rec in stats[stats.alpha == EVAL["alpha"]].itertuples():
        for tag in ["normal", "external"]:
            a = data[tag]
            for y in np.unique(a["label"]):
                ix = selected(a, tag) & (a["label"] == y)
                groups = [("all", ix)]
                if tag == "external":
                    groups.extend((serial, ix & (a["serial"]==serial))
                                  for serial in np.unique(a["serial"][ix]))
                for serial, j in groups:
                    for key, k in [("any",j),("correct",j & (a["label"]==a["pred"]))]:
                        rows.append(dict(method=rec.method, tag=tag, vehicle=INFO["classes"][y],
                                         serial=serial, part=key, n=k.sum(), scenes=len(set(a["scene"][k])),
                                         fp=(a[rec.method][k] > rec.threshold).sum(),
                                         scan_fp=(a[rec.method][k] > rec.scan_cut).sum()))
    return rows


def main():
    data = read_groups()
    all_rows = [summarize(data, EVAL[key]) for key in ("alpha", "alpha_secondary")]
    detail, stats, _ = [save(name, x+y) for name, (x,y) in zip(
        ("detail","calibration","controls"), zip(*all_rows))]
    total = save("summary", summarize_families(detail, stats))
    save("recovery", diagnose(data, stats))
    save("paired", pair_counts(data, stats))
    save("vehicles", by_vehicle(data, stats))
    print(total[(total.family == "eight") & (total.alpha == EVAL["alpha"])][
        ["method","auc","wrong_auc","tpr","scan_tpr","fp","wrong_fp","external_fp","noise_8_fp"]
    ].round(4).to_string(index=False))
    write(REPORT/"audit.json", dict(
        reports={k.name:digest(k) for k in REPORT.glob("*.csv") if k.stem in
                 {"summary","detail","calibration","controls","recovery","paired","vehicles"}},
        source=digest(__file__), packs={tag:digest(path(tag)) for tag in GROUPS}))


if __name__ == "__main__":
    main()
