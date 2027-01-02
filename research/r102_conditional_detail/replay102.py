"""Replay the locked neighborhood scores and bind them to the first-round samples."""
import sys
from nuisance102 import (HERE, OUT, P, Q, Source, base, bind, check, compute, digest, hash_array,
                         locked, np, read, restore_state, setup, write)
from evaluate102 import TARGET, Archive, cases, controls, prior, replay, signature
from report88 import auc


def validate(ds):
    folder = OUT/ds/"noise"
    spec = read(folder/"lock.json")
    check(spec["code"] == bind(ds) and spec["fit"] == digest(folder/"fit.json")
          and spec["cal"] == digest(folder/"cal.npz"), "noise lock")
    with np.load(folder/"cal.npz") as data:
        np.testing.assert_array_equal(base.cuts(data["values"], True), spec["cuts"])
    return spec


def binding(ds):
    return dict(code=digest(HERE/"replay102.py"), lock=digest(OUT/ds/"noise"/"lock.json"),
                evaluation=digest(OUT/ds/"evaluation.json"))


def evaluate(ds):
    src = Source(ds)
    locked(src)
    spec = validate(ds)
    state = restore_state(src)
    origin = read(OUT/ds/"evaluation.json")
    check(signature() == origin["signature"], "first replay")
    path = OUT/ds/"noise"
    folder = path/"scores"
    folder.mkdir(exist_ok=True)
    archive = Archive(src)
    stamp = binding(ds)
    logs = {}

    def measure(s, tag, x, info):
        key = prior.group_key(TARGET, s, tag)
        first = origin["groups"][key]
        check(hash_array(x) == first["binding"]["pixels"], key)
        before = OUT/ds/"scores"/(key+".npz")
        check(digest(before) == first["sha"], "paired data")
        with np.load(before) as old:
            for k in info:
                np.testing.assert_array_equal(old[k], info[k])
        data = folder/(key+".npz")
        meta = data.with_suffix(".json")
        if not meta.exists():
            names, vals = compute(src, state, x)
            check(names == spec["names"], "columns")
            np.savez_compressed(data, ids=info["ids"], values=vals)
            write(meta, dict(stamp=stamp, key=key, sha=digest(data), n=len(x), pixels=hash_array(x)))
        rec = read(meta)
        check(rec["stamp"] == stamp and rec["key"] == key and digest(data) == rec["sha"], key)
        logs[key] = rec
        with np.load(data) as saved:
            np.testing.assert_array_equal(saved["ids"], info["ids"])
            return saved["values"]

    print(ds, spec["names"])
    for s, t in cases(ds):
        x, info, *_ = replay(archive, s, t)
        val = measure(s, t, x, info)
        if t == "normal":
            clean = val
            cut = base.cuts(clean)
        if t in ("normal", "external"):
            print(ds, t, np.round(100*(val > spec["cuts"]).mean(0), 2))
        else:
            print(ds, s, t, "AUROC", np.round(100*np.array([auc(a, b) for a, b in zip(clean.T, val.T)]), 2),
                  "TPR", np.round(100*(val > cut).mean(0), 2), flush=True)
    for t, x, info in controls(src):
        val = measure("control", t, x, info)
        print(ds, t, "FP", np.round(100*(val > spec["cuts"]).mean(0), 2))
    check(stamp == binding(ds), "changed replay")
    write(path/"evaluation.json", dict(stamp=stamp, groups=logs, peak=src.pace.maximum))


if __name__ == "__main__":
    setup()
    for dataset in sys.argv[1:] or P["datasets"]:
        evaluate(dataset)
