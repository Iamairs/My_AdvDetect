"""只在两套正常统计与阈值锁定之后，从历史缓存读取评价输入。"""
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import (ROOT, OUT, S, CFG, BATCH, TARGETS, b, classifier, Readout, check, stamp, digest,
                     hash_array, signatures, read, write, pack, unpack)
from scoring074 import capture, probes, arrays
import calibrate074 as cal
from stages071 import predictions

DEST = OUT / "evaluation"
LOCK = DEST / "inputs.json"
DONE = DEST / "complete.json"


def groups(target):
    direct = S["conditions"]
    xfer = [k+"__"+t for t in direct[:S["transfer_count"]] for k in TARGETS[target]["sources"]]
    return [*direct, *xfer, *S["controls"], *("q8__"+t for t in S["storage"])]


def path(target, tag):
    return DEST / target / (tag + ".npz")


def normal(target):
    return unpack(cal.path(target, "normal"), dict(tag="normal", target=target))


def source_info(d, name):
    cfg, link = d.archive.inventory(name)
    sha = link["checkpoint_sha256"]
    expected = TARGETS[name]["sha"] if name in TARGETS else CFG["vit_sha"]
    check(expected == sha, (name, "source"))
    hashes = {}
    for tag in S["conditions"][:S["transfer_count"]]:
        folder = next(ROOT / p / name / tag for p in cfg["archives"]
                      if (ROOT / p / name / tag / "adv_images.npy").exists())
        m = read(folder / "manifest.json")
        check(m["checkpoint_sha256"] == sha and m["adv_sha256"] == link["cache_sha256"][tag], tag)
        hashes[tag] = m["adv_sha256"]
    return dict(sha=sha, context=d.P["context"][name], files=hashes)


def bind(runtime=None):
    frozen = cal.frozen()
    from base057 import source
    d = source()
    from common import SUP
    raw = d.clean("normal")
    inputs = {k: source_info(d, k) for k in [*TARGETS, "vit_tiny_patch16"]}
    for target in TARGETS:
        v = normal(target)
        check(hash_array(raw) == read(cal.path(target,"normal").with_suffix(".json"))["pixels"], "normal")
        a = d.subset(target,"normal")
        for key in ["label","ids","scene","fold","pred"]:
            np.testing.assert_array_equal(v[key],a[key],err_msg=target+" "+key)
    code = signatures("evaluate074.py")
    info = dict(frozen=frozen, inputs=inputs, supplement=digest(SUP), code=code)
    if runtime is not None:
        info["runtime"] = runtime
    if not LOCK.exists():
        write(LOCK, dict(**info, at=stamp()))
    old = read(LOCK)
    check(all(old[k] == v for k,v in info.items()), "binding")
    return d, raw, digest(LOCK)


def raw_group(target, tag, d, raw):
    source, _, role = tag.rpartition("__")
    name = target if source in ("","q8") else source
    control = tag in S["controls"]
    if control:
        from base057 import load_group
        images, _ = load_group(d, raw, tag)
        a = d.subset(target, "external" if tag == "external" else "normal")
    else:
        images = d.cached(name, role, raw)
        a = d.subset(name, role)
        baseline = d.subset(name,"normal")
        for k in ["label","fold","scene"]:
            np.testing.assert_array_equal(baseline[k][a["ids"]], a[k])
        check((~a["success"].astype(bool) |
               ((a["pred"] != a["label"]) & (baseline["pred"][a["ids"]] == a["label"]))).all(), tag)
    check(len(np.unique(a["ids"])) == len(images) == len(a["ids"]), "ids")
    return images, a


def inputs(target, tag, d, raw, base, net, pace, classify=predictions):
    x, a = raw_group(target, tag, d, raw)
    pilot = set(b.scenes(d, "normal", b.split(d)["normal"]))
    allowed = np.isin(a["fold"], S["folds"]) | np.isin(a["scene"], list(pilot))
    check(not set(a["scene"][allowed]) & set(b.scenes(d, "cal", b.split(d)["cal"])), "pilot overlap")
    ids = a["ids"]
    control = tag in S["controls"]
    keep = allowed.copy()
    archive_n, eligible_n = 0, 0
    if not control:
        keep &= a["success"].astype(bool)
        archive_n = int(keep.sum())
        keep &= base["pred"][ids] == a["label"]
        eligible_n = int(keep.sum())
    if tag.startswith("q8__"):
        prior = unpack(path(target, tag.split("__")[1]), dict(freeze=digest(LOCK)))
        keep &= np.isin(ids, prior["ids"])
        x = np.rint(x * 255) / 255
    if "__" in tag:
        received = classify(net, np.ascontiguousarray(x[keep]), pace)
        # 用目标的预测重算成功。来源分类器预测只绑定原有缓存。
        ok = received != a["label"][keep]
        keep[np.flatnonzero(keep)] = ok
        pred = received[ok]
    else:
        pred = None if control and tag != "external" else a["pred"][keep]
    out = {k: a[k][keep] for k in ("ids", "label", "scene", "fold")}
    if tag == "external":
        out["serial"] = np.array([r["serial"] for r in d.external_records()])[keep]
    check(keep.any(), ("no matched examples", target, tag))
    images = np.ascontiguousarray(x[keep])
    b.validate(images)
    expected = TARGETS[target].get("expected_direct")
    if tag in S["conditions"] and expected:
        check(np.isin(out["fold"], S["folds"]).sum() == expected[S["conditions"].index(tag)], "r050 replay")
    return images, out, dict(n=len(images), archive=archive_n, eligible=eligible_n,
                             pixels=hash_array(images), total_scope=int(allowed.sum())), pred


def verified(target, tag, freeze):
    file = path(target,tag)
    meta = read(file.with_suffix(".json"))
    check(meta["target"] == target and meta["tag"] == tag and meta["freeze"] == freeze, file)
    check(meta["sha256"] == digest(file), file)
    return digest(file.with_suffix(".json"))


def checkpointed(x, reader, nets, pace, target, tag, freeze, process=None):
    # 每个工作分段保留完整的 batch 边界。中断后须同时验证图像、模型和代码身份。
    pieces = []
    for start in range(0, len(x), BATCH*BATCH):
        part = x[start:start+BATCH*BATCH]
        token = dict(start=start, n=len(part), target=target, tag=tag, freeze=freeze, pixels=hash_array(part))
        dest = DEST/"segments"/target/tag/f"{start:05d}.npz"
        if dest.with_suffix(".json").exists():
            obs = {k:torch.from_numpy(v) for k,v in unpack(dest,token).items()}
        else:
            obs = (capture if process is None else process)(part, reader, nets, pace)
            pack(dest, {k:v.numpy() for k,v in obs.items()}, token)
        pieces.append(obs)
        end = start+len(part)
        write(DEST/"progress.json", dict(**token, end=end, total=len(x), at=stamp(),
                                       rest=pace.rest, peak=pace.maximum))
        print(stamp(), target, tag, end, "/", len(x), "peak",pace.maximum,
              "cool",round(pace.rest,1),flush=True)
    return {k:torch.cat([p[k] for p in pieces]) for k in pieces[0]}


def run_target(target, d, raw, freeze, pace, execution=None):
    b.setup()
    if execution is None:
        net = classifier(target)
        reader, nets = Readout(target, net), probes()
        classify, process = predictions, None
    else:
        reader, nets = execution.cpu
        net, classify, process = reader.net, execution.classify, execution.capture
    stats = torch.load(cal.DEST / target / "fit.pt", map_location="cpu", weights_only=True)
    base = normal(target)
    records = {}
    for tag in groups(target):
        dest = path(target,tag)
        if not dest.with_suffix(".json").exists():
            check(not DONE.exists(), "complete archive")
            start = time.monotonic()
            x, labels, meta, expected = inputs(target, tag, d, raw, base, net, pace, classify)
            raw_vectors = checkpointed(x, reader, nets, pace, target, tag, freeze, process)
            scores = arrays(raw_vectors, stats)
            meta["prepass_n"] = len(x)
            meta["prediction_disagreement"] = (int((scores["pred"] != expected).sum())
                                               if expected is not None else None)
            meta["recovered_on_replay"] = 0
            if tag not in S["controls"]:
                # 在极接近决策边界时，不同批次或设备会有舍入误差。保留重放仍误判的交集。
                # 所有方法统一选取，先前已要求来源成功和目标原图正确。
                valid = scores["pred"] != labels["label"]
                if not valid.all():
                    check(valid.any(), "empty after replay")
                    meta["recovered_on_replay"] = int((~valid).sum())
                    meta["removed_ids"] = labels["ids"][~valid].tolist()
                    x = x[valid]
                    meta.update(n=len(x), pixels=hash_array(x))
                    labels = {k:v[valid] for k,v in labels.items()}
                    scores = {k:v[valid] for k,v in scores.items()}
            if meta["prediction_disagreement"] or meta["recovered_on_replay"]:
                print("verify numerical boundary", target, tag, meta, flush=True)
            row = dict(**labels, **scores)
            elapsed = round(time.monotonic()-start, 2)
            pack(dest, row, dict(**meta, freeze=freeze, tag=tag, target=target,
                                 seconds=elapsed, peak=pace.maximum, rest=pace.rest))
            n = int(np.isin(row["fold"], S["folds"]).sum())
            print(stamp(), target, tag, "main", n, "pilot", len(x)-n, "s", elapsed, "peak",
                  pace.maximum, "cool", round(pace.rest,1), flush=True)
            del scores, row, x, raw_vectors
        records[tag] = verified(target, tag, freeze)
    return records


def complete():
    state = read(DONE)
    check(read(LOCK)["frozen"] == cal.frozen() and state["freeze"] == digest(LOCK), "evaluation")
    for target in TARGETS:
        for tag in groups(target):
            check(verified(target, tag, state["freeze"]) == state["groups"][target][tag], tag)
    return digest(DONE)


def main():
    if DONE.exists():
        print(complete())
        return
    d, raw, lock = bind()
    pace = d.Pace()
    print(stamp(), "inputs locked",lock, flush=True)
    info = {}
    for target in TARGETS:
        info[target] = run_target(target, d, raw, lock, pace)
        torch.cuda.empty_cache()
    check(lock == digest(LOCK) and read(LOCK)["code"] == signatures("evaluate074.py"), "changed")
    write(DONE, dict(at=stamp(), freeze=lock, groups=info, peak_C=pace.maximum,
                     seconds_cooling=pace.rest, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    print("complete", stamp(), complete(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(b.R["threads"]):
        main()
