"""Hold the source image and its pixels fixed. Change only the receiving classifier."""
import time

import yaml
from common88 import (OUT, HERE, DATASETS, np, check, digest, read, write, hash_array, setup,
                      save, Source, scope, cuts, signature)
from fit88 import get, validate, Detector
from evaluate88 import Archive, binding, load, frozen
from report88 import splits, measure
from audit88 import evaluator, compare

T = yaml.safe_load((HERE / "transfer.yaml").read_text(encoding="utf-8"))
SRC = T["source"]
DEST = OUT / T["root"]


def data(ds, name, tag):
    raw, rec = load(OUT / ds / name, tag, binding(ds, name))
    return {k: v[raw["valid"]] for k, v in raw.items()}, rec


def pair(ds, name, tag, archive, det):
    check(name != SRC, name)
    path = DEST / ds / name / (tag+".npz")
    meta = path.with_suffix(".json")
    origin, info = data(ds, SRC, tag)
    target, _ = data(ds, name, "normal")
    source, _ = data(ds, SRC, "normal")
    ref, _ = data(ds, name, tag)
    ix = np.searchsorted(target["ids"], origin["ids"])
    for field in ("ids", "label", "scene"):
        np.testing.assert_array_equal(target[field][ix], origin[field])
        np.testing.assert_array_equal(source[field][ix], origin[field])
    eligible = (target["views"][ix, 0] == origin["label"]) & (target["archived"][ix] == origin["label"])
    link = dict(frozen=frozen(), code=signature("fit88.py", "evaluate88.py", "transfer88.py", "transfer.yaml"),
                dataset=ds, target=name, source=SRC, condition=tag, input=info["sha"],
                direct=digest(OUT / ds / name / "evaluation.json"))
    if not meta.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        images, keys, _ = archive.load(SRC, tag)
        check(hash_array(images) == info["pixels"], tag)
        loc = np.searchsorted(keys["ids"], origin["ids"][eligible])
        np.testing.assert_array_equal(keys["ids"][loc], origin["ids"][eligible])
        x = images[loc]
        start = time.perf_counter()
        obs = det.run(x)
        seconds = time.perf_counter()-start
        np.testing.assert_allclose(obs["rms"], origin["rms"][eligible], rtol=1e-5, atol=1e-7)
        np.savez_compressed(path, **obs, ids=origin["ids"][eligible])
        write(meta, dict(link=link, sha=digest(path), seconds=seconds, peak=det.src.pace.maximum,
                         input_pixels=hash_array(x)))
    rec = read(meta)
    check(rec["link"] == link and digest(path) == rec["sha"], path)
    return source, target, origin, eligible, ref, path


def analyze(ds, name, tag, sample, fixed):
    source, target, origin, eligible, ref, path = sample
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], origin["ids"][eligible])
        positive = f["views"][:, 0] != origin["label"][eligible]
        values = f["values"][positive, 0]
        ids = f["ids"][positive]
    if not len(values):
        return dict(dataset=ds, target=name, source=SRC, condition=tag, eligible=int(eligible.sum()), n=0,
                    auc=None, tpr5=None, fpr5=None, tpr=None, fpr=None, source_same_pixels=None,
                    joint_direct=0, direct_same=None, transfer_same=None)
    clean = target["values"][:, 0]
    t = cuts(clean)
    scores = measure(clean, values, fixed, t)
    compare(scores, evaluator(clean, values, fixed))
    other = origin["values"][eligible, 0][positive]
    direct = ref["values"][:, 0]
    i, a, b = np.intersect1d(ids, ref["ids"], return_indices=True)
    same = dict(joint_direct=len(i), direct_same=(direct[b] > t).mean() if len(i) else None,
                transfer_same=(values[a] > t).mean() if len(i) else None)
    return dict(dataset=ds, target=name, source=SRC, condition=tag, eligible=int(eligible.sum()), n=len(values),
                **scores, source_same_pixels=(other > cuts(source["values"][:, 0])).mean(), **same)


def main():
    setup()
    frozen()
    rows, files = [], {}
    for ds in DATASETS:
        src = Source(ds)
        sampler, sha = get(src)
        validate(src, SRC, sha)
        archive = Archive(src)
        for name in scope(ds)["targets"]:
            if name == SRC:
                continue
            meta = validate(src, name, sha)
            det = Detector(src, name, sampler)
            det.restore(OUT / ds / name)
            for tag in splits(ds)[T["panel"]]:
                sample = pair(ds, name, tag, archive, det)
                row = analyze(ds, name, tag, sample, meta["cutoffs"][0])
                rows.append(row)
                files[ds+"/"+name+"/"+tag] = digest(sample[-1].with_suffix(".json"))
                if row["n"] == 0:
                    print(ds, name, tag, "no joint errors", flush=True)
                    continue
                print(ds, name, tag, row["n"], "/", row["eligible"], "tpr5", round(row["tpr5"]*100, 2),
                      "same pixels on source", round(row["source_same_pixels"]*100, 2), flush=True)
            del det
    save("transfer.csv", rows)
    write(DEST / "results.json", dict(frozen=frozen(), report=digest(OUT / "report.json"), files=files,
          table=digest(OUT / "transfer.csv")))


if __name__ == "__main__":
    main()
