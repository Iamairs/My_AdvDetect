"""Check all denominators, sampled inputs and metrics without relying on the ROC implementation."""
import csv
from collections import Counter

from common88 import (OUT, ROOT, HERE, M, S, R, A, DATASETS, np, torch, check, digest, read, write, hash_array,
                      setup, Source, model_hash)
from fit88 import get, validate
from evaluate88 import load, tags, frozen, binding
from sklearn.metrics import roc_auc_score, roc_curve


def table(file, *cols):
    with (OUT / file).open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    indexed = {tuple(item[k] for k in cols): item for item in data}
    check(len(indexed) == len(data), "non-unique results")
    return indexed


def evaluator(clean, pos, threshold):
    scores = np.r_[clean, pos]
    labels = np.arange(len(scores)) >= len(clean)
    fp, tp, _ = roc_curve(labels, scores, drop_intermediate=False)
    ok = fp <= S["alpha"]
    return dict(auc=roc_auc_score(labels, scores), fpr5=fp[ok][-1], tpr5=tp[ok].max(),
                fpr=np.mean(clean > threshold), tpr=np.mean(pos > threshold))


def compare(record, actual):
    err = max(abs(float(record[key])-val) for key, val in actual.items())
    check(err < 1.e-12, ("result mismatch", record, actual))
    return float(err)


def audit():
    setup()
    doc = read(OUT / "report.json")
    check(doc["frozen"] == frozen() and doc["code"] == digest(HERE / "report88.py"), "report")
    for k, h in doc["tables"].items():
        check(digest(OUT/k) == h, k)
    rows = table("conditions.csv", "dataset", "target", "method", "condition")
    macros = table("summary.csv", "dataset", "target", "method", "panel")
    normals = table("clean.csv", "dataset", "target", "method", "sample")
    matched = table("matched.csv", "dataset", "target", "condition")
    seen = dict(conditions=0, summary=0, clean=0, matched=0)
    overlap, tracked = {}, {}
    errors = []
    for ds in DATASETS:
        src = Source(ds)
        sampler, sha = get(src)
        check(src.d.P["thermal"]["limit"] == R["thermal"], "temperature policy")
        fit, cal, test = [src.images(k) for k in ("fit", "cal17", "normal")]
        sampler.test(src.images("dev")[0])
        if ds == "mstar":
            overlap = {k: dict(Counter(r["model_split"] for r in l)) for k, l in src.d.records().items()}
        data = {}
        for name, target in src.spec["targets"].items():
            path = OUT / ds / name
            check(doc["inputs"][ds+"/"+name] == digest(path/"evaluation.json"), path)
            if ds == "mstar":
                checkpoint = torch.load(ROOT / target["checkpoint"], map_location="cpu", weights_only=True)
                check(checkpoint["dataset_manifest_sha256"] == M["manifest"], name)
                del checkpoint
            meta = validate(src, name, sha)
            check(meta["fit"]["pixels"] == hash_array(fit[0]) and meta["cal_pixels"] == hash_array(cal[0]), name)
            with np.load(path / "cal.npz", allow_pickle=False) as f:
                for k,v in cal[1].items():
                    np.testing.assert_array_equal(f[k], v)
                rank = int(np.ceil((len(f["ids"])+1)*(1-S["alpha"])))
                thresholds = np.partition(f["values"], rank-1, axis=0)[rank-1]
                np.testing.assert_array_equal(thresholds, meta["cutoffs"])
                np.testing.assert_array_equal((f["values"] > thresholds).sum(0), meta["alarms"])
            link = binding(ds, name)
            samples = {}
            for tag in tags(ds):
                z, info = load(path, tag, link)
                valid = z["valid"]
                check(0 < len(np.unique(z["ids"])) == len(valid), tag)
                check(info["origin"]["target"] == model_hash(ds, name), "attack source")
                check(z["values"].shape == (len(valid), len(meta["cutoffs"])) and
                      z["views"].shape == (len(valid), A["draws"]+1), tag)
                check(np.isfinite(z["values"]).all(), tag)
                if tag in ("external", "normal"):
                    check(valid.all(), "unfiltered negatives")
                    if tag == "normal":
                        check(info["pixels"] == hash_array(test[0]), name)
                        for k, v in test[1].items():
                            np.testing.assert_array_equal(z[k], v)
                        normal = z
                else:
                    ix = np.searchsorted(normal["ids"], z["ids"])
                    for k in ("ids", "label", "scene"):
                        np.testing.assert_array_equal(z[k], normal[k][ix])
                    y = z["label"]
                    check(((normal["archived"][ix] == y) & (z["archived"] != y)).all(), tag)
                    np.testing.assert_array_equal(valid, (normal["views"][ix, 0] == y) & (z["views"][:, 0] != y))
                same = (z["views"] == z["views"][:, :1]).all(1)
                np.testing.assert_allclose(z["values"][same, 0], z["values"][same, 1], rtol=1.e-5)
                samples[tag] = {k: v[valid] for k, v in z.items()}
            data[name] = (samples, thresholds)
            for j, method in enumerate(meta["link"]["names"]):
                results = {}
                for tag, z in samples.items():
                    idx = (ds, name, method, tag)
                    val = z["values"][:, j]
                    if tag in ("normal", "external"):
                        a = val > thresholds[j]
                        wrong = z["label"] != z["views"][:, 0]
                        errors.append(compare(normals[idx], dict(n=len(val), fp=a.sum(), fpr=a.mean(),
                                                      errors=wrong.sum(), fp_error=(a & wrong).sum())))
                        seen["clean"] += 1
                        continue
                    res = evaluator(normal["values"][:, j], val, thresholds[j])
                    results[tag] = res
                    errors.append(compare(rows[idx], dict(n=len(val), **res)))
                    seen["conditions"] += 1
                panels = {"three": [k for k in results if ds != "mstar" or k.endswith("_8_255")]}
                if ds == "mstar":
                    panels["eight"] = list(results)
                for panel, which in panels.items():
                    check(len(which) == (3 if panel == "three" else 8), panel)
                    expect = {field: np.mean([results[k][field] for k in which]) for field in res}
                    errors.append(compare(macros[ds, name, method, panel], expect))
                    seen["summary"] += 1
            tracked[ds+"/"+name] = dict(n=len(normal["ids"]), target=model_hash(ds, name), sampler=sha)
            print("checked", ds, name, flush=True)
        for tag in src.spec["conditions"]:
            common = None
            for samples, _ in data.values():
                ids = samples[tag]["ids"]
                common = ids if common is None else np.intersect1d(common, ids)
            for name, (samples, thresholds) in data.items():
                p = samples[tag]
                mask = np.isin(p["ids"], common)
                res = evaluator(samples["normal"]["values"][:, 0], p["values"][mask, 0], thresholds[0])
                errors.append(compare(matched[ds, name, tag], dict(n=len(common), **res)))
                seen["matched"] += 1
    check(seen == dict(conditions=len(rows), summary=len(macros), clean=len(normals), matched=len(matched)), seen)
    print(seen, "max abs", max(errors), "overlap", overlap, flush=True)
    write(OUT / "audit.json", dict(report=digest(OUT / "report.json"), code=digest(HERE / "audit88.py"),
          rows=seen, max_abs=max(errors), classifier_roles=overlap, models=tracked))


if __name__ == "__main__":
    audit()
