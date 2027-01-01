"""Replay only the existing direct samples after validating all ten locks."""
from pathlib import Path
import sys
import time

from common88 import (ROOT, OUT, P, C, M, DATASETS, np, check, hash_array, read, write,
                      model_hash, signature, digest, setup, Source, check_x, cuts)
from fit88 import get, validate, Detector, all_hashes


def frozen():
    path = OUT / "frozen.json"
    state = read(path)
    check(state["locks"] == all_hashes() and state["code"] == signature("fit88.py"), "not frozen")
    return digest(path)


def tags(ds):
    if ds == "mstar":
        return ["normal", "external", *M["conditions"]]
    return ["normal", *C["conditions"]]


def fields(a, pos):
    return dict(ids=a["ids"][pos], scene=a["scene"][pos], label=a["label"][pos], archived=a["pred"][pos])


def bound(x, base, cfg):
    if cfg["norm"] == "Linf":
        check(np.abs(x-base).max() <= cfg["epsilon"]+1e-6, cfg)


class Archive:
    def __init__(self, src):
        self.src, self.ds = src, src.ds
        self.ids = src.ids["normal"]
        if self.ds == "mstar":
            self.raw = src.d.clean("normal")
            self.other = src.d.external()
            for x in [self.raw, self.other]:
                check_x(x, self.ds)
        else:
            check(digest(src.base / "summary.json") == P[self.ds]["summary_sha"], self.ds)
            self.summary = read(src.base / "summary.json")
            self.raw, self.keys = src.images("normal")

    def mstar(self, name, tag):
        d = self.src.d
        sha = model_hash(self.ds, name)
        cfg, binding = d.archive.inventory(name)
        check(binding["checkpoint_sha256"] == sha, name)
        a = d.subset(name, tag)
        ix = np.flatnonzero(a["fold"] == M["fold"])
        check(len(np.unique(a["ids"])) == len(a["ids"]), tag)
        info = dict(context=d.P["context"][name], target=sha, available=len(ix))
        if tag in ("normal", "external"):
            data = self.raw if tag == "normal" else self.other
            keys = fields(a, ix)
            if tag == "normal":
                np.testing.assert_array_equal(keys["ids"], self.ids)
            check(len(ix) == M[tag], tag)
            return data[keys["ids"]], keys, info
        clean = d.subset(name, "normal")
        for key in ("label", "fold", "scene"):
            np.testing.assert_array_equal(a[key], clean[key][a["ids"]])
        if tag in ("cw", "deepfool"):
            from common import BIND, SUP
            check(sha in BIND["files"].values(), tag)
            attack = next(x for x in BIND["config"]["attacks"] if x["name"] == tag)
            info.update(bundle=digest(SUP), attack=attack)
        else:
            folder = next(ROOT / p / name / tag for p in cfg["archives"]
                          if (ROOT / p / name / tag / "adv_images.npy").exists())
            meta = read(folder / "manifest.json")
            check(meta["checkpoint_sha256"] == sha and meta["adv_sha256"] == binding["cache_sha256"][tag], tag)
            attack = meta["attack"]
            check(attack["name"] == tag.split("_")[0] and
                  np.isclose(attack["epsilon"], int(tag.split("_")[1])/255), tag)
            info.update(bundle=meta["adv_sha256"], attack=attack)
        ok = clean["pred"][a["ids"]] == a["label"]
        success = a["success"].astype(bool)
        check((~success | (ok & (a["pred"] != a["label"]))).all(), tag)
        info.update(correct=int(ok[ix].sum()))
        ix = ix[success[ix]]
        keys = fields(a, ix)
        x = d.cached(name, tag, self.raw)[ix]
        bound(x, self.raw[keys["ids"]], attack)
        return x, keys, info

    def cifar(self, name, tag):
        from scripts.studies.cifar100.evaluate_detectors import read_cache
        src = self.src
        prior = self.summary[name]
        sha = model_hash(self.ds, name)
        check(prior["classifier"]["checkpoint_sha256"] == sha, name)
        path = src.base / name / "clean_predictions.int64.npy"
        check(digest(path) == prior["classifier"]["clean_predictions_sha256"], name)
        clean = np.load(path, allow_pickle=False)
        info = dict(target=sha, available=len(self.ids), summary=P[self.ds]["summary_sha"])
        if tag == "normal":
            return self.raw, dict(**self.keys, archived=clean[self.ids]), info
        y = src.test_y
        arr, pred, directory, batch = read_cache(prior["attacks"][tag], sha, src.manifest,
                                                 tag, y, np.arange(len(y)), clean)
        folder = Path(directory)
        attack = read(folder / "manifest.json")["binding"]["attack"]
        check(attack["norm"] == "Linf" and np.isclose(attack["epsilon"], C["epsilon_255"]/255), tag)
        ok = clean[self.ids] == y[self.ids]
        success = ok & (pred[self.ids] != y[self.ids])
        ix = self.ids[success]
        info.update(correct=int(ok.sum()), attack=attack, batch=batch, manifest=digest(folder / "manifest.json"),
                    bundle=digest(folder / "adv_images.float32.bin"))
        x = arr[ix]
        bound(x, self.raw[success], attack)
        return x, dict(ids=ix, scene=ix, label=y[ix], archived=pred[ix]), info

    def load(self, name, tag):
        return (self.mstar if self.ds == "mstar" else self.cifar)(name, tag)


def binding(ds, name):
    return dict(code=signature("fit88.py", "evaluate88.py"), all=frozen(),
                lock=digest(OUT / ds / name / "lock.json"), dataset=ds, target=name, source=name)


def load(path, tag, link):
    file = path / "scores" / (tag+".npz")
    meta = read(file.with_suffix(".json"))
    check(meta["link"] == link and meta["tag"] == tag and meta["sha"] == digest(file), file)
    with np.load(file, allow_pickle=False) as f:
        result = dict(f)
    check(int(result["valid"].sum()) == meta["valid"] and len(result["ids"]) == meta["n"], tag)
    return result, meta


def replay(archive, det, meta):
    ds, name = archive.ds, det.name
    path = OUT / ds / name
    (path / "scores").mkdir(exist_ok=True)
    link = binding(ds, name)
    groups = {}
    for tag in tags(ds):
        file = path / "scores" / (tag+".npz")
        infofile = file.with_suffix(".json")
        if not infofile.exists():
            x, keys, origin = archive.load(name, tag)
            start = time.perf_counter()
            obs = det.run(x)
            seconds = time.perf_counter()-start
            pred = obs["views"][:, 0]
            if tag in ("normal", "external"):
                valid = np.ones(len(x), bool)
            else:
                ix = np.searchsorted(normal["ids"], keys["ids"])
                np.testing.assert_array_equal(normal["ids"][ix], keys["ids"])
                np.testing.assert_array_equal(normal["label"][ix], keys["label"])
                valid = (normal["views"][ix, 0] == keys["label"]) & (pred != keys["label"])
            check(valid.any() and len(x) == len(np.unique(keys["ids"])), tag)
            np.savez_compressed(file, **keys, **obs, valid=valid)
            write(infofile, dict(link=link, tag=tag, sha=digest(file), origin=origin, pixels=hash_array(x),
                  n=len(x), valid=int(valid.sum()), pred_diff=int((pred != keys["archived"]).sum()),
                  seconds=seconds, peak=det.src.pace.maximum))
            del x
        sample, info = load(path, tag, link)
        groups[tag] = info
        v = sample["values"][sample["valid"], 0]
        if tag == "normal":
            normal = sample
            threshold = cuts(v)
            check((np.diff(sample["ids"]) > 0).all(), "sorted clean indices")
        print(ds, name, tag, len(v), "/", info["n"], "alarm@5", int((v > threshold).sum()),
              "fixed", int((v > meta["cutoffs"][0]).sum()), "sec", round(info["seconds"], 2),
              "peak", info["peak"], flush=True)
    write(path / "evaluation.json", dict(link=link, groups=groups))


def run(ds, models):
    src = Source(ds)
    sampler, sha = get(src)
    archive = None
    for name in models or src.spec["targets"]:
        meta = validate(src, name, sha)
        if archive is None:
            archive = Archive(src)
        det = Detector(src, name, sampler)
        det.restore(OUT / ds / name)
        replay(archive, det, meta)
        del det


if __name__ == "__main__":
    setup()
    print("locked", frozen(), flush=True)
    if len(sys.argv) > 1:
        run(sys.argv[1], sys.argv[2:])
    else:
        for dataset in DATASETS:
            run(dataset, [])
