"""Only replay archived classifier errors after the three normal-only detectors are frozen."""
import io
import sys
from PIL import Image
from score102 import (DEV, HERE, OUT, P, TARGET, Source, Study, base, check, digest, hash_array,
                      locked, np, read, setup, write)
from evaluate88 import Archive, tags
from report88 import auc
from capture056 import inputs as old_controls

sys.path.insert(0, str(HERE.parent/"r100_orbit_transfer"))
import evaluate100 as prior

CTRL = P["controls"]
ORBIT = ["flow_3", "flow_21"]


def signature():
    return dict(code=digest(HERE/"evaluate102.py"), source=prior.stamp(),
                locks={d: digest(OUT/d/"lock.json") for d in P["datasets"]})


def cases(ds):
    for t in tags(ds):
        yield TARGET, t
    for s in P["sources"][ds]:
        for t in prior.P["transfer"][ds]:
            yield s, t


def controls(src):
    x, info = src.images("normal")
    if src.ds == "mstar":
        for tag in ("brightness", "speckle", "gaussian4", "noise_8"):
            y = old_controls(src.d, src.d.clean("normal"), tag)[0][src.ids["normal"]]
            old = read(base.ROOT/base.M["previous"]/"evaluation.json")
            check(hash_array(y) == old["groups"][tag]["pixels"], tag)
            yield tag, y, info
    else:
        rng = np.random.default_rng(CTRL["seed"])
        yield "brightness", (x*CTRL["brightness"]).clip(0, 1), info
        std = CTRL["gaussian_std_255"]/255.
        yield "gaussian4", (x+std*rng.standard_normal(x.shape, dtype=np.float32)).clip(0, 1), info
        eps = CTRL["uniform_half_255"]/255.
        yield "noise_8", (x+rng.uniform(-eps, eps, x.shape).astype(np.float32)).clip(0, 1), info
        y = np.empty_like(x)
        for j, im in enumerate(x):
            f = io.BytesIO()
            Image.fromarray((im.transpose(1, 2, 0)*255).round().astype(np.uint8)).save(
                f, format="JPEG", quality=CTRL["jpeg"])
            with Image.open(f) as img:
                y[j] = np.asarray(img).transpose(2, 0, 1)/255.
        yield "jpeg", y, info


def replay(archive, s, tag):
    ds = archive.ds
    x, meta, pred, record = prior.inputs(archive, s, tag)
    if ds == "cifar100":
        return x, meta, pred, None, record["sha"]
    old, ref = prior.recover(ds, TARGET, s, tag)
    pos = np.searchsorted(meta["ids"], old["ids"]) if np.all(np.diff(meta["ids"]) > 0) else None
    if pos is None:
        mapping = {v: i for i, v in enumerate(meta["ids"])}
        pos = [mapping[i] for i in old["ids"]]
    for key in meta:
        np.testing.assert_array_equal(meta[key][pos], old[key])
    check(hash_array(x[pos]) == ref["pixels"], "pixels")
    order = prior.load_normal(ds, TARGET)["methods"]
    return x[pos], {k: v[pos] for k, v in meta.items()}, old["pred"], old["values"][:, [
        order.index(m) for m in ORBIT]], ref["sha"]


def evaluate(ds):
    src = Source(ds)
    stamp = signature()
    spec = locked(src)
    det = Study(src)
    folder = OUT/ds/"scores"
    folder.mkdir(exist_ok=True)
    archive = Archive(src)
    history = {}

    def measure(s, tag, x, meta, prev=None, other=None, upstream=None):
        key = prior.group_key(TARGET, s, tag)
        file = folder/(key+".npz")
        log = file.with_suffix(".json")
        binding = dict(signature=stamp, dataset=ds, source=s, condition=tag,
                       pixels=hash_array(x), reference=upstream)
        if not log.exists():
            names, obs = det.run(x)
            check(names == spec["methods"], "methods")
            if prev is not None:
                np.testing.assert_array_equal(obs["views"][:, 0], prev)
            if other is not None:
                obs["orbit"] = other
            np.savez_compressed(file, **obs, **meta)
            write(log, dict(binding=binding, sha=digest(file), n=len(x)))
        log_data = read(log)
        check(log_data["binding"] == binding and digest(file) == log_data["sha"], file)
        history[key] = log_data
        with np.load(file) as f:
            for k, v in meta.items():
                np.testing.assert_array_equal(f[k], v)
            if prev is not None:
                np.testing.assert_array_equal(f["views"][:, 0], prev)
            return f["values"]

    for source, tag in cases(ds):
        x, meta, pred, other, sha = replay(archive, source, tag)
        values = measure(source, tag, x, meta, pred, other, sha)
        if tag == "normal":
            normal, ids, correct = values, meta["ids"], pred == meta["label"]
            cut = base.cuts(normal)
            print(ds, "FPR", spec["methods"], np.round(100*(values > spec["cuts"]).mean(0), 2))
        elif tag == "external":
            print(ds, tag, np.round(100*(values > spec["cuts"]).mean(0), 2))
        else:
            ix = np.searchsorted(ids, meta["ids"])
            np.testing.assert_array_equal(ids[ix], meta["ids"])
            check(correct[ix].all() and (pred != meta["label"]).all(), "success")
            scores = [auc(a, b) for a, b in zip(normal.T, values.T)]
            print(ds, source, tag, len(x), "AUROC", np.round(100*np.array(scores), 2),
                  "TPR", np.round(100*(values > cut).mean(0), 2), flush=True)
    for tag, x, meta in controls(src):
        values = measure("control", tag, x, meta)
        print(ds, tag, "FPR", np.round(100*(values > spec["cuts"]).mean(0), 2))
    check(stamp == signature(), "changed during evaluation")
    write(OUT/ds/"evaluation.json", dict(signature=stamp, groups=history, peak=src.pace.maximum))


if __name__ == "__main__":
    setup()
    for dataset in sys.argv[1:] or P["datasets"]:
        evaluate(dataset)
