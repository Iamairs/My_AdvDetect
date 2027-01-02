"""Verify paired evaluation archives, recompute operating points and matched differences."""
import csv
import numpy as np
from scipy.stats import rankdata

from evaluate102 import OUT, P, TARGET, prior, base, read, digest, check, signature
import replay102 as noise
import color_replay102 as color
import response_replay102 as response
import spatial_replay102 as spatial
import depend_replay102 as depend
import gram_replay102 as gram
import moment_replay102 as moment
import regress_replay102 as regress

EXTRA = {"noise": noise, "color": color, "spatial": spatial, "response": response, "depend": depend, "gram": gram, "moment": moment, "regress": regress}


def save(path, rows):
    with (OUT/path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def key_info(tag):
    return tag.split("__", 1) if "__" in tag else (TARGET, tag)


def packs(ds):
    folder = OUT/ds
    record = read(folder/"evaluation.json")
    check(record["signature"] == signature(), "evaluation")
    names, fixed, blocks = [], [], {}
    groups = list(record["groups"])
    for i, (label, extra) in enumerate([("", None), *EXTRA.items()]):
        if label == "color" and ds == "mstar":
            continue
        root = folder/label
        log = read(root/"evaluation.json")
        spec = read(root/"lock.json")
        check(list(log["groups"]) == groups and digest(root/"cal.npz") == spec["cal"], "group set")
        if extra:
            check(log["stamp"] == extra.binding(ds), label)
        cols = spec.get("methods", spec.get("names"))
        check(not set(cols).intersection(names), "duplicate")
        with np.load(root/"cal.npz") as cal:
            np.testing.assert_array_equal(base.cuts(cal["values"], True), spec["cuts"])
        names += cols
        fixed += spec["cuts"]
        for key, rec in log["groups"].items():
            path = root/"scores"/(key+".npz")
            check(digest(path) == rec["sha"] and read(path.with_suffix(".json")) == rec, path)
            with np.load(path) as f:
                if not extra:
                    blocks[key] = {k: f[k] for k in f.files}
                else:
                    check(rec["pixels"] == record["groups"][key]["binding"]["pixels"], key)
                    np.testing.assert_array_equal(f["ids"], blocks[key]["ids"])
                    blocks[key]["values"] = np.column_stack((blocks[key]["values"], f["values"]))
    if ds != "cifar100":
        old = prior.load_normal(ds, TARGET)
        cols = ["flow_3", "flow_21"]
        names += cols
        fixed += [old["cuts"][old["methods"].index(k)] for k in cols]
        for key, data in blocks.items():
            if key.startswith("control__"):
                continue
            s, t = key_info(key)
            old_data, _ = prior.recover(ds, TARGET, s, t)
            np.testing.assert_array_equal(data["ids"], old_data["ids"])
            np.testing.assert_array_equal(data["orbit"], old_data["values"][:, [
                old["methods"].index(k) for k in cols]])
            data["values"] = np.column_stack((data["values"], data["orbit"]))
    ordinary = blocks["normal"]
    direct = np.searchsorted(ordinary["ids"], ordinary["ids"])
    np.testing.assert_array_equal(direct, np.arange(len(direct)))
    for key, data in blocks.items():
        if key not in ("normal", "external") and not key.startswith("control__"):
            j = np.searchsorted(ordinary["ids"], data["ids"])
            for k in ("ids", "label", "scene"):
                np.testing.assert_array_equal(ordinary[k][j], data[k])
            check(np.all(ordinary["views"][j, 0] == data["label"])
                  and np.all(data["views"][:, 0] != data["label"]), "successful attack")
        if not key.startswith("control__"):
            check(data["values"].shape[1] == len(names), key)
        check(np.isfinite(data["values"]).all(), key)
        v = data["values"]
        md = v[:, names.index("within_md")].astype(float)
        np.testing.assert_allclose(v[:, names.index("old_log")], np.log(md.clip(1.e-16)))
        if "feature_only" in names:
            center, spread = read(folder/"color"/"lock.json")["scale"]
            np.testing.assert_allclose(v[:, names.index("feature_only")],
                                       (np.log(md.clip(1.e-20))-center)/spread)
        np.testing.assert_allclose(np.exp(v[:, names.index("unconditional")]),
                                   v[:, names.index("change_layer1")], rtol=1.e-4)
        dep = read(folder/"depend"/"lock.json")
        raw = v[:, [names.index(k) for k in dep["names"][:4]]]
        _, rebuilt = depend.combine(raw, dep["median"], dep["scale"])
        np.testing.assert_allclose(rebuilt, v[:, [names.index(k) for k in dep["names"]]])
    return names, np.asarray(fixed), blocks


def results(ds, names, fixed, blocks):
    normal = blocks["normal"]
    err = normal["views"][:, 0] != normal["label"]
    values = normal["values"]
    cuts = base.cuts(values)
    assert (values > cuts).sum(0).max() <= len(values)*.05
    details, controls, summary = [], [], []
    for tag, obs in blocks.items():
        s, t = key_info(tag)
        n = len(obs["ids"])
        y = obs["values"]
        if s == "control" or t in ("external", "normal"):
            for j in range(y.shape[1]):
                g = y[:, j] > fixed[j]
                wrong = obs["views"][:, 0] != obs["label"]
                controls.append(dict(dataset=ds, method=names[j], sample=t, n=n, fp=int(g.sum()),
                         fpr=g.mean(), n_misclassified=int(wrong.sum()), fp_misclassified=int(g[wrong].sum()),
                         n_correct=int((~wrong).sum()), fp_correct=int(g[~wrong].sum())))
            continue
        for j, m in enumerate(names):
            x, v = values[:, j], y[:, j]
            u = rankdata(np.r_[x, v])[len(x):].sum() - n*(n+1)/2
            a = u/(len(x)*n)
            np.testing.assert_allclose(a, noise.auc(x, v), rtol=0, atol=1.e-12)
            details.append(dict(dataset=ds, source=s, attack=t, method=m, n=n, auroc=a,
                           tpr5=(v > cuts[j]).mean(), tp5=int((v > cuts[j]).sum()),
                           fp5=int((x > cuts[j]).sum()), test_cut=cuts[j], fixed_cut=fixed[j],
                           fixed_tpr=(v > fixed[j]).mean(), fixed_fpr=(x > fixed[j]).mean(),
                           auroc_vs_errors=noise.auc(x[err], v)))
    for s in [TARGET, *P["sources"][ds]]:
        for m in names:
            eligible = [d for d in details if d["method"] == m and d["source"] == s]
            groups = {"all": eligible}
            if ds == "mstar" and s == TARGET:
                groups["six"] = [r for r in eligible if r["attack"] in prior.P["transfer"][ds]]
            for panel, rows in groups.items():
                assert rows
                means = {k: np.mean([r[k] for r in rows]) for k in ["auroc","tpr5","fixed_tpr",
                          "fixed_fpr","auroc_vs_errors"]}
                summary.append(dict(dataset=ds, source=s, method=m, panel=panel, count=len(rows),
                                    n=sum(r["n"] for r in rows), **means))
    return details, controls, summary

def intervals(ds, names, data, summary):
    """Same sampled test images for every method and condition. Recompute ROC in each draw."""
    rng = np.random.default_rng(P["bootstrap"]["seed"])
    normal = data["normal"]
    groups = [t for t in base.scope(ds)["conditions"]]
    selected = ["within_md", "union_both", "both", "highpass", "detail", "union_highpass",
                "deviation", "joint_md", "gram_both", "joint_gram_both", "union_detail", "log_matrix", "joint_log_matrix",
                "change_layer1", "residual", "joint_residual"]
    if ds != "cifar100":
        selected.append("flow_21")
    actual = {r["method"]: r for r in summary if r["source"] == TARGET and r["panel"] == "all"}
    repeats = P["bootstrap"]["repeats"]
    if ds == "mstar":
        scenes, h = np.unique(normal["scene"], return_inverse=True)
        counts = rng.multinomial(len(scenes), np.full(len(scenes), 1/len(scenes)), repeats)[:, h]
    else:
        counts = np.empty((repeats, len(normal["ids"])), dtype=np.int16)
        for c in np.unique(normal["label"]):
            loc = np.flatnonzero(normal["label"] == c)
            counts[:, loc] = rng.multinomial(len(loc), np.full(len(loc), 1/len(loc)), repeats)
    counts = np.vstack([np.ones(counts.shape[1], dtype=np.int16), counts]).astype(np.int16)
    total = counts.sum(1)
    rank = total-np.floor(total*base.S["alpha"]).astype(int)
    samples = {}
    for name in selected:
        col = names.index(name)
        x = normal["values"][:, col]
        order = np.argsort(x)
        s = x[order]
        cumulative = counts[:, order].cumsum(1, dtype=np.int32)
        threshold = s[(cumulative < rank[:, None]).sum(1)]
        cf = np.pad(cumulative, ((0, 0), (1, 0)))
        estimates = []
        for g in groups:
            y = data[g]["values"][:, col]
            index = np.searchsorted(normal["ids"], data[g]["ids"])
            w = counts[:, index]
            left = np.searchsorted(s, y, side="left")
            right = np.searchsorted(s, y, side="right")
            num = ((cf[:, left]+cf[:, right])*w).sum(1)
            tp = (w*(y > threshold[:, None])).sum(1)
            denom = w.sum(1)
            check((denom > 0).all(), "empty resample")
            estimates.append(np.stack([num/(2*total*denom), tp/denom], 1))
        obs = np.mean(estimates, axis=0)
        np.testing.assert_allclose(obs[0], [actual[name]["auroc"], actual[name]["tpr5"]], atol=1.e-12)
        samples[name] = obs
    pairs = [(k, "") for k in samples]
    pairs += [("union_both", k) for k in samples if k != "union_both"]
    pairs += [("both", "highpass"), ("joint_md", "within_md"),
              ("residual", "change_layer1"), ("joint_residual", "within_md")]
    ans = []
    for a, b in pairs:
        value = samples[a]-(samples[b] if b else 0.)
        low, high = np.percentile(value[1:], [2.5, 97.5], axis=0)
        for j, metric in enumerate(("auroc", "tpr5")):
            ans.append(dict(dataset=ds, first=a, subtract=b, metric=metric, observed=value[0, j],
                            low=low[j], high=high[j], repeats=repeats))
    return ans


def controls_by_id(ds, names, fixed, blocks):
    """Compare against the same underlying scenes. No pairs are used at inference."""
    rows = []
    for tag, positive in blocks.items():
        src, condition = key_info(tag)
        if src == "control" or condition in ("normal", "external"):
            continue
        for group, negative in blocks.items():
            if group != "normal" and not group.startswith("control__"):
                continue
            idx = np.searchsorted(negative["ids"], positive["ids"])
            np.testing.assert_array_equal(negative["ids"][idx], positive["ids"])
            for j in range(negative["values"].shape[1]):
                y, x = positive["values"][:, j], negative["values"][idx, j]
                rows.append(dict(dataset=ds, source=src, attack=condition, method=names[j],
                                 negative=group, n=len(y), auroc=noise.auc(x, y),
                                 tpr5=(y > base.cuts(x)).mean(), fixed_fpr=(x > fixed[j]).mean(),
                                 fixed_tpr=(y > fixed[j]).mean(), paired_win=(y > x).mean()))
    return rows


def main():
    all_details, all_ctrl, all_summaries, all_ci, paired = [], [], [], [], []
    for ds in P["datasets"]:
        names, fixed, blocks = packs(ds)
        details, ctrl, summary = results(ds, names, fixed, blocks)
        print(ds, len(names), "methods", len(details), "metrics", flush=True)
        all_summaries.extend(summary)
        all_ctrl.extend(ctrl)
        all_details.extend(details)
        all_ci.extend(intervals(ds, names, blocks, summary))
        paired.extend(controls_by_id(ds, names, fixed, blocks))
    for name, rows in [("summary.csv", all_summaries), ("metrics.csv", all_details),
                       ("controls.csv", all_ctrl), ("intervals.csv", all_ci), ("same_ids.csv", paired)]:
        save(name, rows)
        print(name, len(rows), digest(OUT/name))


if __name__ == "__main__":
    main()
