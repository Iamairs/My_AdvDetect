"""Analysis only. Ground truth is first used here to define reporting groups."""

from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import yaml

from assets import CFG, ROOT, OUT, PLAN, AUDIT, CONFIG, HERE, load, read_json, require, sha
from geometry import circular
from score import threshold, split


def auc(neg, pos):
    return (rankdata(np.r_[neg, pos])[len(neg) :].mean() - (len(pos) + 1) / 2) / len(neg)


def pct(x):
    return 100 * np.mean(x) if len(x) else np.nan


def levels(score, parts):
    t = np.empty(len(score))
    for j, te in enumerate(parts):
        t[te] = threshold(score[parts[(j + 1) % 3]])
    return t


def report(name, tables):
    src, _, ev = load(name)
    d = dict(np.load(OUT / f"{name}_details.npz"))
    scores = dict(np.load(OUT / f"{name}_scores.npz"))
    n = len(ev["label"])
    m = len(src["cal_angle"])
    y, pred, az = ev["label"], ev["predictions"], ev["az"]
    ok = y == pred[0]
    parts = split(ev["scene"])
    hits = (pred != y) & ok
    baseline = ev["layer_soft"]
    ref = levels(baseline[0], parts)
    for method in [*scores, "shift"]:
        z = scores.get(method, scores["original"])
        q = z[m:].reshape(pred.shape) if method != "shift" else d["shift"]
        t = levels(q[0], parts) if method != "shift" else d["adjust_threshold"]
        for cal, cut in [("source", threshold(z[:m])), ("target", t), ("locked", ref)]:
            if (
                cal == "locked"
                and method not in ["original", "inferred"]
                and not method.startswith("offset")
            ):
                continue
            flags = q > cut
            fp = flags[0]
            for j, role in enumerate(ev["roles"][1:], 1):
                valid = hits[j]
                pos = q[j, valid]
                det = flags[j, valid]
                orig = (baseline[j] > ref)[valid]
                tables["metrics"].append(
                    dict(
                        model=name,
                        method=method,
                        cal=cal,
                        attack=role,
                        budget=int(role.split("_")[1]),
                        n=n,
                        fp=fp.sum(),
                        fpr=pct(fp),
                        wrong=(~ok).sum(),
                        wrong_fp=fp[~ok].sum(),
                        fpr_wrong=pct(fp[~ok]),
                        fpr_right=pct(fp[ok]),
                        pos=len(pos),
                        tp=det.sum(),
                        tpr=pct(det),
                        tpr_all=pct(flags[j]),
                        auc=auc(q[0], pos),
                        auc_wrong=auc(q[0, ~ok], pos),
                        gained=(det & ~orig).sum(),
                        lost=(~det & orig).sum(),
                    )
                )
    base = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    binding = read_json(ROOT / base["output_dir"] / f"{name}_binding.json")
    labels = {r["png_sha256"]: r["label"] for r in binding["cal"]}
    cy = np.array([labels[h] for h in src["cal_hash"]])
    c_ok = src["cal_logits"].argmax(1) == cy
    c = np.flatnonzero(c_ok)
    te = np.flatnonzero(ok)
    gap = circular(src["cal_angle"][c, None], az[te][None, :])
    gap[cy[c, None] != y[te][None, :]] = np.inf
    close = gap.min(1) <= CFG["grid"]
    match = te[gap.argmin(1)[close]]
    ix = c[close]
    for tag, ids in [
        ("source", np.arange(m)),
        ("target", m + np.arange(n)),
        ("source_correct", c),
        ("target_correct", m + te),
        ("source_matched", ix),
        ("target_matched", m + match),
    ]:
        q = scores["original"][ids]
        total = d["raw"][ids]
        sub = d["discount"][ids]
        row = dict(
            model=name,
            group=tag,
            n=len(ids),
            unique=len(np.unique(ids)),
            median=np.median(q),
            p95=np.quantile(q, 0.95),
            mean=q.mean(),
            source_fpr=pct(q > threshold(scores["original"][:m])),
            raw=total.mean(),
            removed=sub.mean(),
        )
        for i in range(3):
            row.update(
                {
                    f"raw{i}": total[:, i].mean(),
                    f"removed{i}": sub[:, i].mean(),
                    f"layer{i}": (total - sub)[:, i].mean(),
                }
            )
        tables["domain"].append(row)
    for j, role in enumerate(ev["roles"]):
        mask = hits[j] if j else np.ones(n, bool)
        err = d["angle_error"][m:].reshape(pred.shape)[j, mask]
        tables["az_error"].append(
            dict(
                model=name,
                role=role,
                n=len(err),
                median=np.median(err),
                p90=np.quantile(err, 0.9),
                within15=pct(err <= 15),
            )
        )
        if not j:
            continue
        w = np.flatnonzero(~ok)
        a = np.flatnonzero(mask)
        angular = circular(az[w, None], az[a][None, :])
        valid = (
            (ev["scene"][w, None] != ev["scene"][a][None, :])
            & (pred[0, w, None] == pred[j, a][None, :])
            & (angular <= CFG["matched_radius_deg"])
        )
        for mode in ["predicted", "both"]:
            if mode == "both":
                valid &= y[w, None] == y[a][None, :]
            distances = np.where(valid, angular, np.inf)
            ii = np.flatnonzero(valid.any(1))
            aa = a[distances[ii].argmin(1)]
            ww = w[ii]
            for wi, ai in zip(ww, aa):
                s0, s1 = baseline[0, wi], baseline[j, ai]
                tables["matches"].append(
                    dict(
                        model=name,
                        attack=role,
                        mode=mode,
                        wrong_id=wi,
                        adv_id=ai,
                        cls=pred[0, wi],
                        clean_label=y[wi],
                        adv_label=y[ai],
                        gap=circular(az[wi], az[ai]),
                        clean_score=s0,
                        adv_score=s1,
                        clean_alarm=s0 > ref[wi],
                        adv_alarm=s1 > ref[ai],
                        win=(s1 > s0) + 0.5 * (s1 == s0),
                    )
                )
            x, z = baseline[0, ww], baseline[j, aa]
            tables["matched"].append(
                dict(
                    model=name,
                    attack=role,
                    mode=mode,
                    wrong=len(w),
                    matched=len(ww),
                    unique_attacks=len(np.unique(aa)),
                    wins=(z > x).sum(),
                    win=pct((z > x) + 0.5 * (z == x)),
                    clean_alarm=pct(x > ref[ww]),
                    adv_alarm=pct(z > ref[aa]),
                    clean_median=np.median(x) if len(x) else np.nan,
                    adv_median=np.median(z) if len(z) else np.nan,
                )
            )
    coverage = pd.read_csv(OUT / f"{name}_coverage.csv")
    tables["coverage"].append(
        dict(
            model=name,
            **{
                f"{k}_{p}": coverage[k].quantile(p / 100)
                for k in ["span", "scenes", "effective_images", "effective_scenes"]
                for p in [10, 50, 90]
            },
        )
    )


if __name__ == "__main__":
    tables = defaultdict(list)
    checks = read_json(OUT / "checks.json")
    for p in [
        CONFIG,
        HERE / "score.py",
        HERE / "geometry.py",
        HERE / "assets.py",
        HERE / "extract.py",
    ]:
        require(sha(p) == checks[p.name], p)
    for name in PLAN["models"]:
        for tag in ["scores", "details"]:
            p = OUT / f"{name}_{tag}.npz"
            require(sha(p) == checks[p.name], p)
        report(name, tables)
    q = pd.DataFrame(tables["metrics"])
    old = pd.read_csv(AUDIT / "metrics.csv")
    for cal, label in [("target", "15deg"), ("source", "17deg")]:
        a = q.query("method=='original' and cal==@cal").set_index(["model", "attack"]).sort_index()
        b = (
            old.query("method=='layer_soft' and cal==@label")
            .set_index(["model", "condition"])
            .sort_index()
        )
        require(list(a.index) == list(b.index), "attack order")
        for k in ["tpr", "tpr_all", "auc", "fpr", "fp", "pos", "tp", "fpr_wrong"]:
            require(np.allclose(a[k], b[k], atol=1e-8, rtol=0), k)
    cols = ["fpr", "fpr_right", "fpr_wrong", "tpr", "auc", "auc_wrong", "tpr_all"]
    tab = q.groupby(["cal", "method"])[cols].mean()
    tab["tpr4"] = q[q.budget == 4].groupby(["cal", "method"]).tpr.mean()
    tab["tpr8"] = q[q.budget == 8].groupby(["cal", "method"]).tpr.mean()
    tables["summary"] = tab.reset_index()
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f"{key}.csv", index=False)
    print("48 original rows verified")
    print(tab.loc["target"].round(4).to_string())
    print(tab.loc["source"].loc[["original", "shift", "class_md", "knn"]].round(4).to_string())
