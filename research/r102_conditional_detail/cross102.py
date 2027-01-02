"""Apply a single frozen normal-image detector to each receiver, including non-ResNets."""
import yaml
from range102 import (HERE, OUT, P, Source, base, check, digest, hash_array, load, np,
                      read, setup, write, scores, signature as range_identity)
from depend102 import TARGET, combine, development, get, Detector, validate

C = yaml.safe_load((HERE/"cross.yaml").read_text(encoding="utf-8"))
DEST = OUT/"cross"


def signature(ds, name):
    return dict(code=digest(HERE/"cross102.py"), cfg=digest(HERE/"cross.yaml"),
                range=range_identity(ds), ref=digest(OUT/ds/"range"/"lock.json"),
                classifier=digest(base.OUT/ds/name/"lock.json"))


def columns(ds, raw, md, spec):
    data = np.column_stack([raw[:, :3], np.log(md.astype(float).clip(min=1.e-16))])
    names, v = combine(data, spec["median"], spec["scale"])
    r = read(OUT/ds/"range"/"lock.json")
    check(r["signature"] == range_identity(ds), "range")
    return names+r["names"], np.column_stack([v, scores(v, spec, r["limits"])])


def detector(src, name):
    sampler, sha = get(src)
    validate(src, name, sha)
    det = Detector(src, name, sampler)
    det.restore(base.OUT/src.ds/name)
    check(det.names[0] == "within_md", "distance")
    return det


def seal(src, dep, name):
    ds = src.ds
    path = DEST/ds/name
    path.mkdir(exist_ok=True, parents=True)
    key = signature(ds, name)
    if (path/"lock.json").exists():
        verify(ds, name)
        return
    det = detector(src, name)
    dev = development(src)
    check(hash_array(dev) == read(OUT/ds/"depend"/"fit.json")["dev_hash"], "normal split")
    md = det.run(dev)["values"][:, 0]
    low, top = np.quantile(np.log(md.astype(float).clip(min=1.e-16)), [.5, 1-base.S["alpha"]])
    check(top > low, "scale")
    spec = dict(median=dep["median"][:-1]+[low], scale=dep["scale"][:-1]+[top-low])
    with np.load(base.OUT/ds/name/"cal.npz") as a, np.load(OUT/ds/"depend"/"cal.npz") as b:
        np.testing.assert_array_equal(a["ids"], b["ids"])
        names, v = columns(ds, b["values"], a["values"][:, 0], spec)
        if name == TARGET:
            np.testing.assert_allclose(b["values"], v[:, :7], rtol=1.e-5, atol=1.e-6)
        np.savez_compressed(path/"cal.npz", ids=a["ids"], values=v)
    check(key == signature(ds, name), "changed")
    write(path/"lock.json", dict(**spec, key=key, names=names, cuts=base.cuts(v, True).tolist(),
                                 cal=digest(path/"cal.npz")))
    print(ds, name, "frozen", flush=True)


def verify(ds, name):
    path = DEST/ds/name
    spec = read(path/"lock.json")
    check(spec["key"] == signature(ds, name) and spec["cal"] == digest(path/"cal.npz"), "lock")
    with np.load(path/"cal.npz") as f:
        np.testing.assert_array_equal(spec["cuts"], base.cuts(f["values"], True))
    return spec


if __name__ == "__main__":
    setup()
    for ds in C["datasets"]:
        source = Source(ds)
        spec, _ = load(source)
        for arch in source.spec["targets"]:
            seal(source, spec, arch)
