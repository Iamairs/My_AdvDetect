"""Replay the locked neighborhood scores and bind them to the first-round samples."""
import sys
from gram102 import (HERE, OUT, P, extract, distances, Source, base, check, combine, digest, hash_array, restore,
                      np, read, setup, write)
from evaluate102 import TARGET, Archive, cases, controls, prior, replay, signature
from report88 import auc


def binding(ds):
    return dict(code=digest(HERE/"gram_replay102.py"), lock=digest(OUT/ds/"gram"/"lock.json"),
                evaluation=digest(OUT/ds/"evaluation.json"))


def evaluate(ds):
    src = Source(ds)
    spec, dep, state, params = restore(src)
    origin = read(OUT/ds/"evaluation.json")
    check(signature() == origin["signature"], "first replay")
    path = OUT/ds/"gram"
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
            md = old["values"][:, read(OUT/ds/"lock.json")["methods"].index("within_md")]
            for k in info:
                np.testing.assert_array_equal(old[k], info[k])
        data = folder/(key+".npz")
        meta = data.with_suffix(".json")
        if not meta.exists():
            obs = distances(extract(src, state, x), params)
            vals = combine(obs, np.log(md.astype(float).clip(min=1.e-16)), dep, spec["median"], spec["scale"])
            check(vals.shape[1] == len(spec["names"]) and np.isfinite(vals).all(), "columns")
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
