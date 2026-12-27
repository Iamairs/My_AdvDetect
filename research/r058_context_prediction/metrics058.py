"""Identical calibration sets, a posteriori equal false alarm counts, and full denominators."""
import numpy as np
import pandas as pd

from data058 import P, TAGS, OUT, check, threshold, scan, auc


def table(df, name, folder="report"):
    dest = OUT / folder / (name + ".csv")
    dest.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(dest, encoding="utf-8", index=False, lineterminator="\n")


def frames(data, scores, alpha=None, match=True):
    alpha = P["alpha"] if alpha is None else alpha
    n, ext = data["normal"], data["external"]
    wrong = n["pred"] != n["label"]
    ext_ok = ext["pred"] == ext["label"]
    check(all(np.unique(x["ids"]).size == len(x["ids"]) for x in data.values()), "repeated rows")
    eligible = {t: np.isin(n["ids"], data[t]["ids"]) for t in TAGS}
    summary, detail = [], []
    for method in scores["cal"]:
        s = {k: np.asarray(v[method]) for k, v in scores.items()}
        check(all(a.shape == (len(data[k]["ids"]),) and np.isfinite(a).all() for k, a in s.items()), method)
        rules = {"calibrated": threshold(s["cal"], alpha)}
        if match:
            rules["matched"] = scan(s["normal"], alpha)
        for kind, q in rules.items():
            base = dict(method=method, alpha=alpha, rule=kind, threshold=q)
            decisions = {k: v > q for k, v in s.items()}
            f, e = decisions["normal"], decisions["external"]
            rows = []
            for tag in TAGS:
                a = data[tag]
                pos = s[tag][a["success"]]
                neg = eligible[tag]
                tp = int((pos > q).sum())
                rows.append(dict(**base, tag=tag, tp=tp, total=len(pos), tpr=tp/len(pos),
                                 auc=auc(pos, s["normal"][neg]), auc_wrong=auc(pos, s["normal"][neg & wrong]),
                                 neg=int(neg.sum()), wrong=int((neg & wrong).sum())))
            detail.extend(rows)
            tpr = [r["tpr"] for r in rows]
            summary.append(dict(
                **base, cal_fp=int(decisions["cal"].sum()), calibration=len(s["cal"]),
                tp=sum(r["tp"] for r in rows), total=sum(r["total"] for r in rows),
                tpr=np.mean(tpr), auc=np.mean([r["auc"] for r in rows]),
                auc_wrong=np.mean([r["auc_wrong"] for r in rows]),
                lo=np.mean(tpr[:3]), hi=np.mean(tpr[3:6]), six=np.mean(tpr[:6]), cw=tpr[-2], df=tpr[-1],
                fp=int(f.sum()), ordinary=len(f), fpr=f.mean(), wrong_fp=int(f[wrong].sum()),
                wrong=int(wrong.sum()), external_fp=int(e.sum()), external=len(e), external_fpr=e.mean(),
                ext_ok_fp=int(e[ext_ok].sum()), ext_ok=int(ext_ok.sum()),
                **{t: int(decisions[t].sum()) for t in P["controls"][1:] if t in s},
            ))
    return pd.DataFrame(summary), pd.DataFrame(detail)


def preview(summary, kind="calibrated"):
    keys = ["method", "tpr", "auc", "lo", "hi", "cw", "df", "fp", "wrong_fp", "external_fp", "external_fpr"]
    print(summary.loc[summary.rule == kind, keys].round(4).to_string(index=False), flush=True)
