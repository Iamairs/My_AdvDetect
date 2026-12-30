"""两边的拟合统计量、每一折的阈值全部落盘后，才能读取攻击评价数据。"""
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import (OUT, S, SEEDS, TARGETS, data, normal_layout, classifier, Readout, b,
                     h, op, signatures, clean_fit, check, read, write, stamp, digest, hash_array,
                     save_torch, pack, unpack, cutoff)
from scoring074 import COLUMNS, probes, fit, capture, arrays, model_ids
from train074 import trained

DEST = OUT / "calibration"
LOCK = DEST / "frozen.json"
NORMAL = ("fit", "dev", "cal17", "normal")


def recipe():
    return dict(training=trained(), code=signatures("scoring074.py", "calibrate074.py"),
                md=digest(op.PREV / "score071.py"), batches=digest(op.HERE / "score073.py"))


def path(target, tag):
    return DEST / target / (tag + ".npz")


def split_cal(row, cal_ids):
    yield "pilot", np.isin(row["ids"], cal_ids)
    for fold in S["folds"]:
        yield str(fold), row["fold"] == fold


def thresholds(rows, cal_ids):
    rule = {}
    names = {}
    samples = {"source": (rows["cal17"], slice(None))}
    samples.update({k: (rows["normal"], ix) for k, ix in split_cal(rows["normal"], cal_ids)})
    for group, (row, ix) in samples.items():
        names[group] = row["ids"][ix].tolist()
        rule[group] = {rule: {k: cutoff(row[k][ix], rate) for k in COLUMNS}
                       for rule, rate in (("fixed", S["main_alpha"]), ("strict", S["strict_alpha"]))}
    return dict(limits=rule, cal_ids=names)


def verify(target, spec):
    info = read(DEST / target / "thresholds.json")
    check(info["recipe"] == spec and info["target"] == target, "wrong frozen target")
    for name, sha in info["artifacts"].items():
        check(digest(DEST / target / name) == sha, name)
    return info


def frozen():
    info = read(LOCK)
    check(info["recipe"] == recipe(), "scoring recipe changed")
    for k in TARGETS:
        verify(k, info["recipe"])
        check(digest(DEST / k / "thresholds.json") == info["targets"][k], k)
    return digest(LOCK)


def collect(target, d, spec, pace):
    root = DEST / target
    if (root / "thresholds.json").exists():
        verify(target, spec)
        return
    check(not LOCK.exists(), "calibration locked")
    b.setup()
    net = classifier(target)
    reader = Readout(target, net)
    nets = probes()
    obs, hashes = {}, {}
    ids = b.split(d)
    fit_x, dev_x = clean_fit(d)
    layout = normal_layout(d)
    maps = reader.verify(dev_x[:op.T["batch"]])
    for tag in NORMAL:
        start = time.monotonic()
        if tag == "normal":
            labels = layout
            x = d.clean(tag)
            b.validate(x)
        else:
            ix = ids[tag]
            labels = dict(ids=ix, label=d.labels(tag)[ix], scene=b.scenes(d, tag, ix))
            x = {"fit": fit_x, "dev": dev_x}.get(tag)
            if x is None:
                x = b.load_clean(d, tag)[0]
        pixels = hash_array(x if isinstance(x, np.ndarray) else x.cpu().numpy())
        v = capture(x, reader, nets, pace)
        if tag == "fit":
            stats = fit(v, torch.from_numpy(labels["label"]).long())
            root.mkdir(exist_ok=True, parents=True)
            save_torch(root / "fit.pt", stats)
            hashes["fit.pt"] = digest(root / "fit.pt")
        row = dict(**arrays(v, stats), **labels)
        pack(path(target, tag), row, dict(recipe=spec, target=target, tag=tag, pixels=pixels, n=len(x)))
        hashes[tag + ".npz"] = digest(path(target, tag))
        hashes[tag + ".json"] = digest(path(target, tag).with_suffix(".json"))
        obs[tag] = row
        print(stamp(), target, tag, len(x), "time", round(time.monotonic()-start,1),
              "peak", pace.maximum, "rest", round(pace.rest,1), flush=True)
    q = thresholds(obs, ids["cal"])
    old = {}
    if target == "resnet18":
        for seed, key in zip(SEEDS, ["R", "R2"], strict=True):
            for name, file, ref in (("response", h.DST / str(seed) / "limits.json", "sensor"),
                                    ("joint", op.OUT / "conditional" / str(seed) / "limits.json",
                                     "sensor_score_joint")):
                archive = read(file)["limits"]
                for k, label in (("pilot", "cal"), ("source", "cal17")):
                    for r, suffix in (("fixed", "main"), ("strict", "strict")):
                        a = q["limits"][k][r][key+"_"+name]
                        c = archive[label+"_"+suffix][ref]
                        np.testing.assert_allclose(a, c, rtol=2e-5, atol=1e-7)
                        old["_".join([key,name,k,r])] = abs(a-c)
    check(spec == recipe(), "different calibration")
    write(root / "thresholds.json", dict(**q, target=target, recipe=spec, at=stamp(), checks=maps,
          counts=model_ids(nets), artifacts=hashes, previous_limit_errors=old))
    print("thresholds", target, "archived checks", len(old), "max diff", max(old.values(), default=None),
          flush=True)


def run():
    if LOCK.exists():
        print(frozen())
        return
    spec = recipe()
    d = data()
    pace = d.Pace()
    for target in TARGETS:
        collect(target, d, spec, pace)
        verify(target, spec)
        torch.cuda.empty_cache()
    write(LOCK, dict(recipe=spec, at=stamp(), targets={k:digest(DEST / k / "thresholds.json") for k in TARGETS},
                     peak=pace.maximum, seconds_cooling=pace.rest))
    print(stamp(), "frozen", frozen(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(b.R["threads"]):
        run()
