"""Direct receiver checks with identical self-supervised weights across architectures."""
import sys
from cross102 import (C, DEST, HERE, OUT, TARGET, Source, base, check, columns, detector, digest,
                      hash_array, load, np, read, setup, verify, write)
from depend102 import compute
from evaluate102 import Archive, controls, prior, tags


def binding(ds, name):
    return dict(code=digest(HERE/"cross_replay102.py"), lock=digest(DEST/ds/name/"lock.json"),
                source=digest(base.OUT/ds/name/"evaluation.json"))


def run(src, state, name, kind):
    ds = src.ds
    spec = verify(ds, name)
    path = DEST/ds/name
    archive = Archive(src) if kind == "direct" else None
    model = detector(src, name) if kind == "controls" and name != TARGET else None
    stamp = binding(ds, name)
    log = {}
    folder = path/"scores"
    folder.mkdir(exist_ok=True)
    ref = read(OUT/ds/"depend"/"evaluation.json")["groups"]
    cases = ((tag, None, None) for tag in tags(ds)) if archive else controls(src)
    for tag, x, info in cases:
        target = folder/(tag+".npz")
        manifest = target.with_suffix(".json")
        if not manifest.exists():
            if archive:
                x, info, pred, old = prior.inputs(archive, name, tag)
                orig, meta = prior.recorded(ds, name, tag)
                check(meta == old, "cache")
                md = orig["values"][orig["valid"], 0]
            else:
                pred = None
                md = None if model is None else model.run(x)["values"][:, 0]
            px = hash_array(x)
            key = tag if archive else "control__"+tag
            if key in ref and ref[key]["pixels"] == px:
                f = OUT/ds/"depend"/"scores"/(key+".npz")
                check(digest(f) == ref[key]["sha"], "shared image")
                with np.load(f) as a:
                    np.testing.assert_array_equal(info["ids"], a["ids"])
                    raw = a["values"]
                    if md is None:
                        md = np.exp(raw[:, 3])
            else:
                check(md is not None, tag)
                raw = compute(src, state, x, md)
            labels, v = columns(ds, raw, md, spec)
            check(labels == spec["names"] and np.isfinite(v).all(), "values")
            if name == TARGET and ref[key]["pixels"] == px:
                np.testing.assert_allclose(v[:, :7], raw, rtol=1.e-4, atol=2.e-5)
            if pred is not None:
                info = dict(**info, pred=pred)
            np.savez_compressed(target, **info, values=v)
            write(manifest, dict(binding=stamp, n=len(v), pixels=px, sha=digest(target)))
        rec = read(manifest)
        check(stamp == rec["binding"] and digest(target) == rec["sha"], tag)
        log[tag] = rec
    check(stamp == binding(ds, name), "changed")
    write(path/(kind+".json"), log)
    print(ds, name, kind, len(log), "done", flush=True)


if __name__ == "__main__":
    setup()
    for dataset in C["datasets"]:
        for arch in base.scope(dataset)["targets"]:
            verify(dataset, arch)
    for kind in sys.argv[1:] or ("direct", "controls"):
        check(kind in ("direct", "controls"), kind)
        for dataset in C["datasets"]:
            src = Source(dataset)
            _, state = load(src)
            for arch in src.spec["targets"]:
                run(src, state, arch, kind)
