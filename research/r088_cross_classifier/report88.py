"""Recompute test ROC, fixed-cutoff rates and changes in the predicted class."""
from common88 import P, S, C, M, ROOT, OUT, HERE, DATASETS, np, check, read, write, digest, save, scope, cuts
from evaluate88 import tags, load, binding, frozen


def read_groups(ds, name):
    path = OUT / ds / name
    link = binding(ds, name)
    meta = read(path / "lock.json")
    record = read(path / "evaluation.json")
    check(record["link"] == link and list(record["groups"]) == tags(ds), "evaluation")
    packs = {}
    for tag in tags(ds):
        raw, info = load(path, tag, link)
        check(info == record["groups"][tag], tag)
        packs[tag] = {k: v[raw["valid"]] for k, v in raw.items()}
    return packs, meta["link"]["names"], np.array(meta["cutoffs"]), record["groups"]


def splits(ds):
    all_tags = scope(ds)["conditions"]
    shared = [k+"_8_255" if ds == "mstar" else k for k in C["conditions"]]
    check(set(shared) <= set(all_tags), "8/255")
    return {"three": shared, **({"eight": all_tags} if ds == "mstar" else {})}


def changed(p):
    return (p["views"][:, 1:] != p["views"][:, :1]).any(1)


def ratio(hit, base):
    return (hit & base).sum()/base.sum() if base.any() else None


def auc(clean, pos):
    s = np.sort(clean)
    return (np.searchsorted(s, pos, "left") + np.searchsorted(s, pos, "right")).mean()/(2*len(s))


def measure(negative, pos, cutoff, empirical):
    return dict(auc=auc(negative, pos), tpr5=(pos > empirical).mean(),
                fpr5=(negative > empirical).mean(), tpr=(pos > cutoff).mean(),
                fpr=(negative > cutoff).mean())


def clean_row(index, p, j, threshold, empirical):
    score = p["values"][:, j]
    alarm = score > threshold
    fail, switch = p["views"][:, 0] != p["label"], changed(p)
    return dict(**index, n=len(p["ids"]), threshold=threshold, empirical=empirical,
                n_scenes=len(np.unique(p["scene"])), errors=fail.sum(), acc=1-fail.mean(),
                fp=alarm.sum(), fpr=alarm.mean(), fp_error=(alarm & fail).sum(),
                fpr_error=ratio(alarm, fail), fpr_right=ratio(alarm, ~fail), switch=switch.sum(),
                fp_switch=(alarm & switch).sum(), fpr_switch=ratio(alarm, switch),
                fpr_stable=ratio(alarm, ~switch), median=np.median(score), q95=np.quantile(score, .95),
                max=score.max(), rms=np.median(p["rms"]))


def summary(ds, name, data, clean, rows, macros):
    packs, methods, fixed, groups = data
    normal = packs["normal"]
    empirical = cuts(normal["values"])
    for j, method in enumerate(methods):
        index = dict(dataset=ds, target=name, source=name, method=method)
        for tag in ["normal"] + (["external"] if ds == "mstar" else []):
            clean.append(clean_row(dict(**index, sample=tag), packs[tag], j, fixed[j], empirical[j]))
        neg = normal["values"][:, j]
        detail = {}
        for tag in scope(ds)["conditions"]:
            item, info = packs[tag], groups[tag]
            pos = item["values"][:, j]
            t = empirical[j]
            switch = changed(item)
            metrics = measure(neg, pos, fixed[j], t)
            detail[tag] = dict(**index, condition=tag, available=info["origin"]["available"],
                               correct=info["origin"]["correct"], archived=info["n"], pred_diff=info["pred_diff"],
                               n=len(pos), **metrics, tp5=(pos > t).sum(), tp=(pos > fixed[j]).sum(),
                               switch=switch.sum(), switch_frac=switch.mean(), stable=(~switch).sum(),
                               tp5_stable=((pos > t) & ~switch).sum(), tpr5_stable=ratio(pos > t, ~switch),
                               tpr5_switch=ratio(pos > t, switch), median=np.median(pos), rms=np.median(item["rms"]))
            rows.append(detail[tag])
        for panel, which in splits(ds).items():
            cond = [detail[tag] for tag in which]
            avg = {key: np.mean([v[key] for v in cond])
                   for key in ("auc", "tpr5", "fpr5", "tpr", "fpr", "switch_frac")}
            macros.append(dict(**index, panel=panel, n=sum(v["n"] for v in cond), **avg,
                               external=(packs["external"]["values"][:, j] > fixed[j]).mean()
                               if "external" in packs else None))


def matched(ds, joint):
    """Hold the base images fixed across targets; each target still gets its own perturbed image."""
    rows = []
    for tag in scope(ds)["conditions"]:
        ids = set.intersection(*(set(d[0][tag]["ids"]) for d in joint.values()))
        check(ids, "no common successes")
        for name, (packs, _, fixed, _) in joint.items():
            normal = packs["normal"]
            item = packs[tag]
            keep = np.isin(item["ids"], list(ids))
            pos = item["values"][keep, 0]
            neg = normal["values"][:, 0]
            check(len(pos) == len(ids), tag)
            rows.append(dict(dataset=ds, target=name, source=name, condition=tag,
                             n=len(ids), **measure(neg, pos, fixed[0], cuts(neg))))
    return rows


def check_previous(data):
    packs, methods, fixed, _ = data
    prev = ROOT / M["previous"]
    check(digest(prev / "lock.json") == M["previous_lock"] and
          digest(prev / "evaluation.json") == M["previous_eval"], "r087")
    lock = read(prev / "lock.json")
    old = read(prev / "evaluation.json")["groups"]
    j, k = methods.index("within_md"), lock["methods"].index("within_md")
    result = []
    for tag, p in packs.items():
        file = prev / "scores" / (tag+".npz")
        check(digest(file) == old[tag]["sha"], file)
        with np.load(file, allow_pickle=False) as q:
            a, b = np.argsort(p["ids"]), np.argsort(q["ids"])
            for key in ("ids", "label", "scene"):
                np.testing.assert_array_equal(p[key][a], q[key][b])
            former, now = q["values"][b, k], p["values"][a, j]
            if tag == "normal":
                before, after = cuts(former), cuts(now)
            result.append(dict(sample=tag, n=len(a), old_t=lock["cuts"][k], t=fixed[j],
                fixed_disagree=np.sum((now > fixed[j]) != (former > lock["cuts"][k])),
                empirical_disagree=np.sum((now > after) != (former > before)),
                predictions_disagree=np.sum(p["views"][a] != q["views"][b]),
                max_abs=np.max(abs(now-former)), median_abs=np.median(abs(now-former))))
    return result


def main():
    clean, rows, macros, common, tracked, replay = [], [], [], [], {}, []
    for ds in DATASETS:
        joint = {}
        for name in scope(ds)["targets"]:
            path = OUT / ds / name
            joint[name] = data = read_groups(ds, name)
            packs, _, _, records = data
            for key in ("ids", "label", "scene"):
                np.testing.assert_array_equal(packs["normal"][key], next(iter(joint.values()))[0]["normal"][key])
            summary(ds, name, data, clean, rows, macros)
            if ds == "mstar" and name == "resnet18":
                save("r087.csv", check_previous(data))
            tracked[ds+"/"+name] = digest(path / "evaluation.json")
            for tag, info in records.items():
                replay.append(dict(dataset=ds, target=name, sample=tag, n=info["n"], valid=info["valid"],
                                   changed=info["pred_diff"], seconds=info["seconds"], peak=info["peak"]))
            for r in macros:
                if (r["dataset"], r["target"], r["method"]) == (ds, name, S["primary"]):
                    print(ds, name, r["panel"], r["n"],
                          np.round([r[k]*100 for k in ("auc", "tpr5", "fpr", "tpr")], 2))
        common.extend(matched(ds, joint))
    files = {"clean.csv": clean, "conditions.csv": rows, "summary.csv": macros,
             "matched.csv": common, "replay.csv": replay}
    for file, table in files.items():
        save(file, table)
    write(OUT / "report.json", dict(code=digest(HERE / "report88.py"), frozen=frozen(), inputs=tracked,
          tables={k: digest(OUT / k) for k in (*files, "r087.csv")}))


if __name__ == "__main__":
    main()
