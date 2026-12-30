"""只读历史非自适应样本。每个目标按自身的干净预测和重放结果确定一套固定分母。"""

import argparse
import time

import numpy as np

import base075 as b
import calibrate075 as cal
from base075 import f, E, TARGETS, check, stamp, digest, read, write, OUT

LOCK = OUT / "inputs.json"
HASH = f.z.hash_array


def bind(d, raw):
    freeze = cal.frozen()
    f.verified_evaluation()
    clean = f.get("normal")
    ids = f.z.split(d)["normal"]
    np.testing.assert_array_equal(clean["ids"], ids)
    sha = HASH(raw[ids])
    check(sha == read(f.where("normal").with_suffix(".json"))["pixels"], "ordinary image order")
    from common import SUP

    sources = {}
    for t, spec in TARGETS.items():
        cfg, link = d.archive.inventory(t)
        check(link["checkpoint_sha256"] == spec["sha"], t)
        files = {}
        for tag in E["transfer"]:
            folder = next(
                b.ROOT / p / t / tag
                for p in cfg["archives"]
                if (b.ROOT / p / t / tag / "adv_images.npy").exists()
            )
            meta = read(folder / "manifest.json")
            check(
                meta["checkpoint_sha256"] == spec["sha"] and meta["adv_sha256"] == link["cache_sha256"][tag],
                tag,
            )
            files[tag] = meta["adv_sha256"]
        sources[t] = dict(checkpoint=spec["sha"], context=d.P["context"][t], archives=files)
    token = dict(
        freeze=freeze,
        sources=sources,
        supplement=digest(SUP),
        clean=sha,
        ids=HASH(ids),
        azimuth=HASH(clean["az"]),
        code=b.signature("evaluate075.py"),
    )
    if not LOCK.exists():
        write(LOCK, dict(**token, at=stamp()))
    check(all(read(LOCK)[k] == v for k, v in token.items()), "input change")
    return digest(LOCK), clean


def identity(target, tag, token):
    return dict(target=target, tag=tag, inputs=token)


def get(target, tag, token):
    return f.unpack(b.path(target, tag), identity(target, tag, token))


def positions(indices, lookup):
    where = np.searchsorted(lookup, indices)
    np.testing.assert_array_equal(lookup[where], indices)
    return where


def candidate(d, target, tag, base):
    src, _, role = tag.rpartition("__")
    src = src or target
    a = d.subset(src, role)
    orig = d.subset(src, "normal")
    ids = a["ids"]
    check(len(np.unique(ids)) == len(ids), "duplicate")
    for k in ("scene", "label", "fold"):
        np.testing.assert_array_equal(a[k], orig[k][ids])
    success = a["success"].astype(bool)
    check(
        (~success | ((orig["pred"][ids] == a["label"]) & (a["pred"] != a["label"]))).all(), "archived success"
    )
    in_test = np.isin(ids, base["ids"])
    possible = np.flatnonzero(in_test & success)
    where = positions(ids[possible], base["ids"])
    correct = base["pred"][where] == a["label"][possible]
    keep = possible[correct]
    matched = where[correct]
    np.testing.assert_array_equal(base["scene"][matched], a["scene"][keep])
    counts = dict(available=int(in_test.sum()), source_success=len(possible), eligible=len(keep))
    return src, role, a, keep, matched, counts


def extract(d, raw, target, net, tag, clean, base):
    if tag == "normal":
        a = d.subset(target, "normal")
        keep = clean["ids"]
        xx = raw[keep]
        az = clean["az"]
        info = dict(available=len(keep), eligible=len(keep))
    else:
        src, role, a, keep, where, info = candidate(d, target, tag, base)
        xx = np.ascontiguousarray(d.cached(src, role, raw)[keep])
        az = base["az"][where]
    if len(xx):
        obs = b.capture(net, xx, target + " " + tag)
        pred = obs["logits"].argmax(1)
    else:
        obs = {k: base[k][:0] for k in ["logits", "x0", "x1", "x2"]}
        pred = base["pred"][:0]
    if tag == "normal":
        valid = np.ones(len(keep), dtype=bool)
        np.testing.assert_array_equal(pred, a["pred"][keep])
        info["natural_errors"] = int((pred != a["label"][keep]).sum())
    else:
        valid = pred != a["label"][keep]
        info["recovered"] = a["ids"][keep[~valid]].tolist()
        if "__" not in tag:
            info["prediction_changes"] = int((pred != a["pred"][keep]).sum())
    info.update(n=int(valid.sum()), pixels=HASH(xx[valid]), candidates=HASH(xx))
    labels = {k: a[k][keep[valid]] for k in ("ids", "scene", "label")}
    data = dict(**labels, pred=pred[valid], az=az[valid], **{k: v[valid] for k, v in obs.items()})
    return data, info


def validate(data, tag, base, clean):
    check(len(np.unique(data["ids"])) == len(data["ids"]), tag)
    np.testing.assert_array_equal(data["pred"], data["logits"].argmax(1))
    if tag == "normal":
        for k in ("ids", "az"):
            np.testing.assert_array_equal(data[k], clean[k])
        check(len(data["ids"]) == E["normal"] and len(set(data["scene"])) == E["scenes"], tag)
    else:
        ids = positions(data["ids"], base["ids"])
        for k in ("az", "label", "scene"):
            np.testing.assert_array_equal(data[k], base[k][ids])
        check((base["pred"][ids] == data["label"]).all() and (data["pred"] != data["label"]).all(), tag)


def marker(target, part):
    return OUT / "features" / target / (part + "_done.json")


def listed(target, part):
    tests = b.groups(target)
    return ["normal", *(tests[: len(E["direct"])] if part == "direct" else tests[len(E["direct"]) :])]


def complete(target, part, token):
    mark = marker(target, part)
    meta = read(mark)
    check(meta["inputs"] == token and list(meta["files"]) == listed(target, part), target)
    for tag, sha in meta["files"].items():
        file = b.path(target, tag)
        check(
            digest(file.with_suffix(".json")) == sha
            and digest(file) == read(file.with_suffix(".json"))["sha256"],
            file,
        )
    return digest(mark)


def evaluate(d, targets, parts):
    cal.frozen()
    raw = d.clean("normal")
    token, clean = bind(d, raw)
    print(stamp(), "Evaluation inputs", token, flush=True)
    for part in parts:
        for target in targets:
            if marker(target, part).exists():
                print("Verified", target, part, complete(target, part, token), flush=True)
                continue
            net = b.classifier(d, target)
            base = None
            records = {}
            for tag in listed(target, part):
                start = time.monotonic()
                file = b.path(target, tag)
                if not file.with_suffix(".json").exists():
                    data, info = extract(d, raw, target, net, tag, clean, base)
                    f.pack(file, data, dict(**identity(target, tag, token), **info))
                data = get(target, tag, token)
                validate(data, tag, base, clean)
                if tag == "normal":
                    base = data
                records[tag] = digest(file.with_suffix(".json"))
                info = read(file.with_suffix(".json"))
                print(
                    stamp(),
                    target,
                    tag,
                    info["n"],
                    "/",
                    info["eligible"],
                    "s",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            del net
            check(read(LOCK)["code"] == b.signature("evaluate075.py") and digest(LOCK) == token, "code")
            write(marker(target, part), dict(inputs=token, files=records, at=stamp()))
            print("Verified", target, part, complete(target, part, token), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    parser.add_argument("--parts", nargs="+", choices=["direct", "transfer"], default=["direct", "transfer"])
    args = parser.parse_args()
    evaluate(b.startup(), args.targets, args.parts)
