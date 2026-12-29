"""Calibrate all seeds on normals, lock scores, then evaluate read-only archives."""
import argparse
import math
import time
from datetime import datetime

import numpy as np
import torch

from base071 import (HERE, ROOT, OUT, DEV, INFO, S, T, P, R, E, check, read, write, digest, hash_array,
                     paced, split, scenes, source_data, checked_model, load_clean, validate,
                     manifest, setup, score_sign, seed_dir)
from fit071 import saved
from score071 import Detectors, process, fit_statistics


def signature():
    return {**score_sign(), "measurement.yaml": digest(HERE / "measurement.yaml")}


def binding(seed):
    folder = seed_dir(seed)
    return dict(code=signature(), seed=seed, fit=digest(folder / "fit.json"),
                weights={k: digest(saved(seed, k)) for k in T["steps"]},
                model=INFO["weight"], dataset=INFO["digest"])


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def cutoff(score, rate):
    k = math.ceil((len(score)+1)*(1-rate))
    check(1 <= k <= len(score), "calibration size")
    return float(np.sort(score)[k-1])


def select_methods(scores):
    return [k for k in scores if k not in ("z", "pred")]


def pack(path, rows, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **rows)
    tmp.replace(path)
    write(path.with_suffix(".json"), dict(**meta, sha256=digest(path), at=stamp()))


def unpack(path, expected=None):
    meta = read(path.with_suffix(".json"))
    check(digest(path) == meta["sha256"], path)
    if expected:
        for k, v in expected.items():
            check(meta[k] == v, (path, k))
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def result_path(seed, tag):
    return seed_dir(seed) / "observations" / (tag+".npz")


def thresholds(seed):
    return seed_dir(seed) / "thresholds.json"


def ensure_frozen(seed, evaluation=False):
    lock = read(thresholds(seed))
    check(lock["binding"] == binding(seed), "changed score or trained model")
    check(lock["stats"] == digest(seed_dir(seed) / "stats.pt"), "changed statistics")
    for group in ("cal", "cal17"):
        check(lock["artifacts"][group] == digest(result_path(seed, group)), group)
    if evaluation:
        overall = read(OUT / "frozen.json")
        check(overall["thresholds"] == {str(s): digest(thresholds(s)) for s in T["seeds"]},
              "all seeds must stay frozen")
    return lock


def read_fit(seed, d):
    meta = read(seed_dir(seed)/"fit.json")
    check(meta["split"] == manifest(d), "sampling mismatch")
    return meta


def fitcal(seed, d, net, pace):
    if thresholds(seed).exists():
        ensure_frozen(seed)
        print("already calibrated", seed, flush=True)
        return
    setup(seed)
    info = read_fit(seed, d)
    det = Detectors(net, seed)
    fit, y = load_clean(d, "fit")
    check(hash_array(fit.cpu().numpy()) == info["fit_pixels"], "fit")
    det.stats = fit_statistics(net, fit, y, det.nets["conflict"], pace)
    sp = seed_dir(seed) / "stats.pt"
    torch.save(det.stats, sp)
    artifacts, limits, binding_seed = {}, {}, binding(seed)
    for tag in ("cal", "cal17"):
        tick = time.monotonic()
        x, labels = load_clean(d, tag)
        ids = split(d)[tag]
        obs = process(det, x, pace)
        methods = select_methods(obs)
        check(set(E["primary"] + E["paired"] + E["references"]) <= set(methods), "missing scores")
        for ref, fpr in (("main", E["fpr"]), ("strict", E["secondary_fpr"])):
            limits[tag+"_"+ref] = {m: cutoff(obs[m], fpr) for m in methods}
        meta = dict(ids=ids, label=labels.cpu().numpy(), scene=scenes(d, tag, ids))
        target = result_path(seed, tag)
        pack(target, dict(**obs, **meta),
             dict(tag=tag, pixels=hash_array(x.cpu().numpy()), binding=binding_seed))
        artifacts[tag] = digest(target)
        print(seed, tag, len(x), "n_scores", len(methods), "peak", pace.maximum,
              "elapsed", round(time.monotonic()-tick, 1), flush=True)
    write(thresholds(seed), dict(binding=binding_seed, stats=digest(sp), artifacts=artifacts,
                                 limits=limits, at=stamp(), names=methods, max_C=pace.maximum))


def freeze():
    start = stamp()
    d, net = source_data(), checked_model()
    pace = d.Pace()
    for seed in T["seeds"]:
        fitcal(seed, d, net, pace)
        ensure_frozen(seed)
    shas = {str(seed): digest(thresholds(seed)) for seed in T["seeds"]}
    if (OUT/"frozen.json").exists():
        check(shas == read(OUT/"frozen.json")["thresholds"], "lock mismatch")
    else:
        write(OUT/"frozen.json", dict(start=start, at=stamp(), thresholds=shas, peak=pace.maximum,
                                      seconds_cooling=pace.rest, code=signature()))
    print("normal-only calibration complete", shas, flush=True)


def prepared(net, seed):
    ensure_frozen(seed, evaluation=True)
    setup(seed)
    det = Detectors(net, seed)
    det.stats = torch.load(seed_dir(seed)/"stats.pt", map_location=DEV, weights_only=True)
    return det


def tags():
    primary = ["normal", *E["controls"], *E["conditions"]]
    more = [name+"__"+tag for name in E["cross_source"] for tag in E["conditions"][:6]]
    return primary + more + ["q8__"+key for key in E["storage"]]


def is_attack(tag):
    return tag not in ("normal", *E["controls"])


def input_for(d, normal, tag):
    """Read the original fold. Metadata is kept entirely outside the scoring API."""
    from base057 import load_group
    idx = split(d)["normal"]
    side = {}
    if "__" in tag:
        name, role = tag.split("__")
    else:
        name, role = P["model"], tag
    if name in (P["model"], "q8"):
        images, a = load_group(d, normal, role)
        side.update(source=INFO["weight"], context=INFO["context"])
    else:
        images = d.cached(name, role, normal)
        a = d.subset(name, role)
        # The local checkpoint remapper is deliberately bound to ResNet18 only.
        # For other sources read the archive identity, without loading that model.
        _, b = d.archive.inventory(name)
        side.update(source=b["checkpoint_sha256"], cache=b["cache_sha256"][role],
                    context=d.P["context"][name])
    if role == "external":
        use = np.isin(a["scene"], scenes(d, "normal", idx))
    else:
        check(np.array_equal(a["scene"], scenes(d, "normal", a["ids"])), "scene ID")
        check(np.array_equal(a["label"], d.labels("normal")[a["ids"]]), "label")
        use = np.isin(a["ids"], idx)
    check(np.all(a["fold"][use] == S["fold"]), "wrong fold")
    check(len(np.unique(a["ids"][use])) == int(use.sum()), "duplicate ids")
    check(not set(a["scene"][use]) & set(scenes(d, "cal", split(d)["cal"])), "cal overlap")
    selected = {k: a[k][use].copy() for k in ("scene", "ids", "label", "fold")}
    if "serial" in a:
        selected["serial"] = a["serial"][use]
    selected["record_pred"] = a["pred"][use]
    selected["archived"] = a["success"][use].astype(bool) if is_attack(tag) else np.zeros(int(use.sum()), bool)
    x = np.ascontiguousarray(images[use])
    if name == "q8":
        x = np.rint(x * 255) / 255
    validate(x)
    side.update(n=len(x), pixels=hash_array(x), conditions=role, group=name)
    return x, selected, side


@torch.inference_mode()
def predictions(net, x, pace):
    blocks = []
    for i in range(0, len(x), R["chunk"]):
        with paced(pace):
            a = torch.from_numpy(x[i:i+R["chunk"]]).to(DEV)
            k = len(a)
            if k < R["chunk"]:
                a = torch.cat([a, a[-1:].expand(R["chunk"]-k, -1, -1, -1)])
            blocks.append(net(a)[:k].argmax(1).cpu().numpy())
    return np.concatenate(blocks)


def load_result(seed, tag):
    return unpack(result_path(seed, tag), dict(tag=tag, cutoff=digest(thresholds(seed))))


def keep_rows(seed, tag, net, x, v, pace):
    # The same positive universe is used for every score, irrespective of an alarm.
    first = T["seeds"][0]
    if seed != first:
        reference = load_result(first, tag)
        keep = np.isin(v["ids"], reference["ids"])
        check(np.array_equal(v["ids"][keep], reference["ids"]), "seed ids")
        return keep, reference["pred"]
    observed = predictions(net, x, pace)
    if not is_attack(tag):
        if tag in ("normal", "external"):
            check(np.array_equal(observed, v["record_pred"]), tag)
        return np.ones(len(x), bool), observed
    base = load_result(first, "normal")
    index = np.searchsorted(base["ids"], v["ids"])
    check(np.array_equal(base["ids"][index], v["ids"]), "matched controls")
    correct = base["pred"][index] == v["label"]
    chosen = v["archived"] & correct & (observed != v["label"])
    if tag.startswith("q8__"):
        reference = load_result(first, tag.split("__")[1])
        chosen &= np.isin(v["ids"], reference["ids"])
    return chosen, observed[chosen]


def evaluate(seed, net, d, pace, normal):
    det = prepared(net, seed)
    read_fit(seed, d)
    sign = digest(thresholds(seed))
    selected = tags() if seed == T["seeds"][0] else E["seeds_sensitivity"]
    for tag in selected:
        target = result_path(seed, tag)
        if target.with_suffix(".json").exists():
            load_result(seed, tag)
            print("verified", seed, tag, flush=True)
            continue
        start = time.monotonic()
        x, v, source = input_for(d, normal, tag)
        keep, pred = keep_rows(seed, tag, net, x, v, pace)
        check(keep.any(), ("no eligible", tag))
        obs = process(det, x[keep], pace)
        # Small differences in batch size can change a prediction very close to a decision tie.
        diff = int((obs["pred"] != pred).sum())
        if diff:
            raise RuntimeError(f"unverified prediction for {tag}: {diff}")
        ix = {k: w[keep] for k, w in v.items()}
        elapsed = time.monotonic() - start
        meta = dict(tag=tag, cutoff=sign, binding=binding(seed), pixels=hash_array(x[keep]),
                    n=int(keep.sum()), parent_scenes=len(set(ix["scene"])), inputs=source,
                    positives_in_archive=int(v["archived"].sum()), seconds=elapsed, peak=pace.maximum)
        pack(target, dict(**obs, **ix), meta)
        print(seed, tag, int(keep.sum()), "/", len(x), "peak", pace.maximum, "seconds", round(elapsed, 1),
              "cool", round(pace.rest, 1), flush=True)
        del x, obs


def assess(selected):
    from base057 import source
    start = stamp()
    for seed in T["seeds"]:
        ensure_frozen(seed, evaluation=True)
    d, net = source(), checked_model()
    pace = d.Pace()
    normal = d.clean("normal")
    for seed in selected:
        evaluate(seed, net, d, pace, normal)
    print("complete", start, stamp(), "peak", pace.maximum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("calibrate", "evaluate"))
    parser.add_argument("--seed", type=int, nargs="+", default=T["seeds"])
    args = parser.parse_args()
    setup()
    if args.step == "calibrate":
        freeze()
    else:
        assess(args.seed)
