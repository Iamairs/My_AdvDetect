"""Per receiver and common-base results. Bound false alarms without extra classifier inference."""
from functools import reduce
import pandas as pd
from cross_replay102 import binding
from cross102 import C, DEST, OUT, TARGET, base, check, digest, np, read, verify
from report88 import auc
from evaluate102 import tags


def recover(ds, name):
    folder = DEST/ds/name
    spec = verify(ds, name)
    log = read(folder/"direct.json")
    check(set(log) == set(tags(ds)), "panel")
    blocks = {}
    for t, rec in log.items():
        p = folder/"scores"/(t+".npz")
        check(read(p.with_suffix(".json")) == rec and rec["binding"] == binding(ds, name)
              and rec["sha"] == digest(p), p)
        with np.load(p) as f:
            blocks[t] = dict(f)
    return spec, blocks


def lower_bounds(ds, name, spec):
    j = spec["names"].index(C["primary"])
    assert spec["names"][0] == "both" and spec["names"][j] == "union_both"
    ref = OUT/ds/"depend"
    groups = read(ref/"evaluation.json")["groups"]
    for key, rec in groups.items():
        if not key.startswith("control__"):
            continue
        p = ref/"scores"/(key+".npz")
        check(digest(p) == rec["sha"], p)
        with np.load(p) as f:
            v = f["values"]
        alarm = (v[:, 0]-spec["median"][0])/spec["scale"][0] > spec["cuts"][j]
        if name == TARGET:
            check(np.all(~alarm | (v[:, j] > spec["cuts"][j])), "bound")
        yield dict(dataset=ds, receiver=name, method=C["primary"], control=key[9:],
                   n=len(v), count=int(alarm.sum()), fpr_min=alarm.mean())


def evaluate(ds):
    models = base.scope(ds)["targets"]
    subset = base.scope(ds)["conditions"]
    groups = {m: recover(ds, m) for m in models}
    common = {t: reduce(np.intersect1d, [d[t]["ids"] for s, d in groups.values()]) for t in subset}
    info, fp, bounds = [], [], []
    for name, (spec, data) in groups.items():
        bounds.extend(lower_bounds(ds, name, spec))
        normal = data["normal"]
        cuts, fixed = base.cuts(normal["values"]), np.asarray(spec["cuts"])
        for g in ("normal", "external"):
            if g not in data:
                continue
            wrong = data[g]["pred"] != data[g]["label"]
            for j, m in enumerate(spec["names"]):
                flag = data[g]["values"][:, j] > fixed[j]
                fp.append(dict(dataset=ds, receiver=name, sample=g, method=m, n=len(flag),
                               false=int(flag.sum()), fpr=flag.mean(), errors=int(wrong.sum()),
                               false_errors=int(flag[wrong].sum())))
        for t in subset:
            s = data[t]
            pos = np.searchsorted(normal["ids"], s["ids"])
            for key in ("ids", "label", "scene"):
                np.testing.assert_array_equal(normal[key][pos], s[key])
            check((normal["pred"][pos] == s["label"]).all() and (s["pred"] != s["label"]).all(), t)
            for panel in ("direct", "common"):
                keep = np.isin(s["ids"], common[t]) if panel == "common" else np.ones(len(pos), bool)
                if panel == "common":
                    np.testing.assert_array_equal(np.sort(s["ids"][keep]), common[t])
                if not keep.any():
                    print("no shared successful base", ds, name, t)
                    continue
                for j, m in enumerate(spec["names"]):
                    y, x = s["values"][keep, j], normal["values"][:, j]
                    info.append(dict(dataset=ds, receiver=name, panel=panel, attack=t, method=m,
                                     n=len(y), auroc=auc(x, y), tpr5=(y > cuts[j]).mean(),
                                     fixed_tpr=(y > fixed[j]).mean(), fixed_fpr=(x > fixed[j]).mean()))
    return info, fp, bounds


if __name__ == "__main__":
    logs = [evaluate(ds) for ds in C["datasets"]]
    metrics, ctrl, limits = [pd.DataFrame(sum(batch, [])) for batch in zip(*logs)]
    cols = ["auroc", "tpr5", "fixed_tpr", "fixed_fpr"]
    ref = pd.read_csv(OUT/"metrics.csv", encoding="utf-8-sig")
    cmp = metrics[(metrics.receiver == TARGET) & (metrics.panel == "direct")]
    match = cmp.merge(ref[ref.source == TARGET], on=["dataset", "method", "attack"],
                      validate="one_to_one")
    check(len(match) == len(cmp)*7//9, "cross-checked columns")
    for c in cols+["n"]:
        np.testing.assert_allclose(match[c+"_x"], match[c+"_y"], atol=1.e-6)
    total = metrics.groupby(["dataset", "receiver", "panel", "method"], sort=False).agg(
        dict(attack="count", n="sum", **{k: "mean" for k in cols})).reset_index()
    for name, tab in [("direct_metrics", metrics), ("direct_normal", ctrl), ("direct_summary", total),
                      ("fpr_lower_bound", limits)]:
        tab.to_csv(DEST/(name+".csv"), encoding="utf-8-sig", index=False)
    cn = total[total.panel == "direct"].copy()
    cn = cn.merge(limits[limits.control == "gaussian4"][["dataset", "receiver", "method", "fpr_min"]],
                  on=["dataset", "receiver", "method"], how="left")
    cn = cn.drop(columns="panel")
    cn[cols+["fpr_min"]] *= 100
    print(cn[cn.method.isin(["old_log","both","union_both","envelope"])].round(2).to_string(index=False))
    cn.method = cn.method.replace(dict(old_log="原条件重采样", both="自监督单独检测", union_both="联合检测",
                         envelope="扩大正常范围", positive="正分数才联合", detail="自监督只用条件残差",
                         highpass="自监督只用高通", union_highpass="联合去掉条件残差", union_detail="联合去掉高通"))
    cn.columns = ["数据集", "接收分类器", "方法", "攻击项数", "成功张次", "AUROC", "TPR@5%", "固定TPR",
                  "固定FPR", "联合检测的高斯噪声误报下界"]
    cn.to_csv(DEST/"各分类器直接检测_百分数.csv", encoding="utf-8-sig", index=False, float_format="%.3f")
