"""同图复测历史检测器。fit/calibrate 只用正常图，evaluate 只读 r071 既有入选行。"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time

import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits
import yaml

import analyze071 as a
import base071 as z
from base071 import HERE, ROOT, check, digest, hash_array, read, write
from stages071 import cutoff, ensure_frozen, input_for, pack, read_fit, stamp, tags, unpack
from advdetect.datasets.phoenix import read_header
from research.r015_sar_benchmark.comparison import SharedReferenceScore
from research.r037_aspect_adaptive.core import AspectDetector, Encoder
from research.r037_aspect_adaptive.prepare import fit_state
from research.r039_cw_deepfool_detectors.run import RestoredSharedReferenceScore


CONFIG = HERE / "legacy071.yaml"
C = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
OUT, CS, AS, HEAD = [ROOT / C[k] for k in ("output", "csrd", "aspect", "head")]
LOCK = OUT / "frozen.json"
STATE = OUT / "gallery.pt"
MODEL = z.P["model"]
SEED = a.SEEDS[0]
FULL = ("csrd", "aspect", "aspect_soft")
SMALL = tuple(k + "_512" for k in FULL)
NAMES = FULL + SMALL
BATCH = z.R["chunk"]
GRID = C["aspect_config"]["angle_grid"]


def path(tag):
    return OUT / "observations" / (tag + ".npz")


def signature():
    return {p.name: digest(p) for p in (HERE / "legacy071.py", CONFIG)}


def original_sources():
    ensure_frozen(SEED, evaluation=True)
    check(digest(z.OUT / "frozen.json") == C["original_lock"], "r071 run")
    for p, sha in C["bindings"].items():
        check(digest(ROOT / p) == sha, p)
    cfg = read(CS / "evaluation_config.json")
    check(cfg["model"] == MODEL and cfg["batch_size"] == BATCH and cfg["variant"] == "linear", "CSRD")
    info = read(AS / f"{MODEL}_binding.json")
    check(
        info["checkpoint_sha256"] == z.INFO["weight"] and info["dataset_sha256"] == z.P["manifest"],
        "historical model",
    )
    prepared = read(HEAD / "prepared.json")
    for name, key in (("head.pt", "head_sha256"), ("normal_state.npz", "normal_sha256")):
        check(digest(HEAD / name) == prepared[key], name)
    stage = read(CS / "stage.json")
    for name in ("clean_scores.npz", "thresholds.json"):
        check(digest(CS / name) == stage["artifacts"][name], name)
    return cfg, info


def weighted_module():
    # The archived fitting script and its model are signed by the thesis's normal-only freeze.
    folder = (ROOT / C["weighted"]).parent
    sys.path.insert(1, str(folder))
    import assets
    import geometry

    check(assets.CONFIG == folder / "protocol.yaml" and geometry.CFG == assets.CFG, "weighted diagnostic")
    program = assets.AUDIT / "normal_detector.py"
    check(digest(program) == assets.PLAN["scripts"][program.name], program)
    spec = importlib.util.spec_from_file_location("frozen_thesis_detector", program)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    check(module.PRIMARY == assets.PLAN["primary"] == "layer_soft", "weighted method")
    return module, assets, geometry


def old_normal(assets):
    info = assets.PLAN["models"][MODEL]
    check(info["checkpoint"] == z.INFO["weight"], "weighted model")
    arrays = []
    for stem, key in (("normal", "data_hash"), ("frozen", "file_hash")):
        p = assets.CACHE / f"{MODEL}_{stem}.npz"
        check(digest(p) == info[key], p)
        with np.load(p, allow_pickle=False) as f:
            arrays.append(dict(f))
    return arrays


def azimuths(d, records):
    from pathlib import Path

    root = Path(d.manifest()["raw_root"])
    values = []
    for r in records:
        p = d.checked(root / r["source"], r["source_sha256"])
        header = read_header(p)[0]
        check(header["ParentScene"] == r["parent_scene"], "raw scene")
        values.append(float(header["TargetAz"]) % 360)
    az = np.array(values, dtype=np.float64)
    check(np.isfinite(az).all(), "azimuth")
    return az


def ordinary_images(d, records):
    chips = []
    for row in records:
        with Image.open(d.checked(d.DATA / row["output"], row["png_sha256"])) as im:
            chips.append(np.asarray(im.convert("L")))
    return np.stack(chips).astype(np.float32)[:, None] / 255


def encoder(net, cfg, info):
    return Encoder(net, cfg["features"][MODEL]["stages"] + info["taps"]).eval()


@torch.no_grad()
def capture(enc, images, pace, *, archived=False, batch=BATCH):
    z.validate(images)
    rows = []
    for i in range(0, len(images), batch):
        with z.paced(pace):
            x = torch.from_numpy(images[i : i + batch]).to(z.DEV)
            n = len(x)
            if not archived and n < batch:
                x = torch.cat([x, x[-1:].expand(batch - n, -1, -1, -1)])
            # r015/r036/the thesis: cuDNN TF32 and unpadded final minibatch.
            # r071: no TF32, deterministic convolutions and fixed minibatch shape.
            if archived:
                with torch.backends.cudnn.flags(
                    enabled=True, benchmark=False, deterministic=False, allow_tf32=True
                ):
                    logits, levels = enc(x)
            else:
                logits, levels = enc(x)
            rows.append([v[:n].cpu() for v in [logits, *levels]])
    logits, *levels = [torch.cat(t) for t in zip(*rows)]
    check(len(levels) == 7 and torch.isfinite(logits).all(), "feature count")
    return logits, levels[:4], levels[4:]


def to_numpy(layers):
    return [x.numpy() for x in layers]


def fit(d, enc, pace, cfg, assets, thesis):
    src, bank = old_normal(assets)
    rows = sorted(
        (r for r in d.manifest()["records"] if r["model_split"] == "train"), key=lambda r: r["output"]
    )
    check(np.array_equal([r["png_sha256"] for r in rows], src["train_hash"]), "old train order")
    check(np.array_equal([r["parent_scene"] for r in rows], src["train_scene"]), "old train scenes")
    keep = ~np.isin(src["train_scene"], src["cal_scene"])
    check(np.array_equal(bank["az"], src["train_angle"][keep]), "weighted order")
    check([len(rows), int(keep.sum())] == [2334, 1705], "old gallery size")
    check(np.array_equal(bank["groups"], src["train_logits"][keep].argmax(1)), "weighted groups")
    # Count image and parent-scene overlap before deciding which source thresholds exist.
    cal17 = d.records()["cal17"]
    used = z.manifest(d)
    overlap = {}
    for group, mask in (("early", np.ones(len(rows), bool)), ("weighted", keep)):
        hashes = set(src["train_hash"][mask])
        scenes = set(src["train_scene"][mask])
        check(scenes.isdisjoint(used["cal"]["scenes"] + used["normal"]["scenes"]), "15-degree overlap")
        overlap[group] = [
            sum(r["png_sha256"] in hashes for r in cal17),
            len(scenes.intersection(used["cal17"]["scenes"])),
        ]
    check(overlap == {"early": [352, 83], "weighted": [271, 63]}, "old source overlap")
    old_logits, old_features, old_aspect = capture(enc, ordinary_images(d, rows), pace, archived=True)
    check(
        np.array_equal(old_logits.argmax(1).numpy(), src["train_logits"].argmax(1)), "old gallery predictions"
    )
    for i, v in enumerate(to_numpy(old_aspect)):
        np.testing.assert_array_equal(v, src[f"train{i}"])
    print("Historical galleries verified", overlap, "peak", pace.maximum, flush=True)
    meta = read_fit(SEED, d)
    x, labels = z.load_clean(d, "fit")
    x = x.cpu().numpy()
    y = labels.cpu()
    check(hash_array(x) == meta["fit_pixels"], "512 fit pixels")
    subset = [d.records()["fit"][i] for i in used["fit"]["ids"]]
    az = azimuths(d, subset)
    logits, features, levels = capture(enc, x, pace)
    small_cfg = dict(cfg["csrd"], references_per_class=C["small_references"])
    small = SharedReferenceScore(features, y, len(z.INFO["classes"]), small_cfg, cfg["seed"])
    early = fit_state(to_numpy(levels), y.numpy(), az, C["aspect_config"])
    soft = thesis.bank(to_numpy(levels), logits.numpy(), az)
    old_csrd = torch.load(CS / "detectors.pt", map_location="cpu", weights_only=True)["CSRD"]
    old_y = torch.tensor([d.manifest()["class_to_index"][r["class"]] for r in rows])
    for ids, classes, k in (
        (old_csrd["reference_ids"], old_y, cfg["csrd"]["references_per_class"]),
        (small.ids, y, C["small_references"]),
    ):
        check(
            ids.shape == (10, k)
            and (classes[ids] == torch.arange(10)[:, None]).all()
            and len(ids.unique()) == 10 * k,
            "medoids",
        )
    state = dict(
        old_features=old_features,
        features=features,
        small_csrd=dict(reference_ids=small.ids, transforms=small.transforms),
        early=early,
        soft={k: torch.from_numpy(v.copy()) for k, v in soft.items()},
        scenes=[r["parent_scene"] for r in subset],
    )
    stats = dict(
        old_source_overlap=overlap,
        fit_hash=meta["fit_pixels"],
        angles=hash_array(az),
        class_counts=torch.bincount(y).tolist(),
        prediction_counts=np.bincount(soft["groups"]).tolist(),
        scenes=len(set(state["scenes"])),
    )
    print("Same 512 fit:", stats, flush=True)
    return state, stats


def bins(az):
    return np.rint(az / GRID).astype(np.int64) % (360 // GRID)


def coordinates(head, layers):
    return torch.cat(
        [
            ((v.double() - getattr(head, f"mean_{i}")) @ getattr(head, f"basis_{i}"))
            / getattr(head, f"std_{i}")
            for i, v in enumerate(layers)
        ],
        1,
    )


class Gallery:
    def __init__(self, cfg, state, thesis, assets, geometry):
        self.thesis = thesis
        self.geometry = geometry
        self.csrd = {}
        self.head = {}
        self.banks = {}
        self.tables = {}
        src, bank = old_normal(assets)
        keep = ~np.isin(src["train_scene"], src["cal_scene"])
        for suffix in ("", "_512"):
            if suffix:
                cs = state["small_csrd"]
                ft = state["features"]
                conf = dict(cfg["csrd"], references_per_class=C["small_references"])
                head = state["early"]
                soft = {k: v.numpy() for k, v in state["soft"].items()}
                scenes = np.array(state["scenes"])
            else:
                cs = torch.load(CS / "detectors.pt", map_location="cpu", weights_only=True)["CSRD"]
                ft = state["old_features"]
                conf = cfg["csrd"]
                head = torch.load(HEAD / "head.pt", map_location="cpu", weights_only=True)
                soft = bank
                scenes = src["train_scene"][keep]
            self.csrd[suffix] = RestoredSharedReferenceScore(ft, cs, conf)
            self.head[suffix] = AspectDetector(None, head).eval()
            self.banks[suffix] = soft
            self.tables[suffix], _ = geometry.locals_for_grid(soft, scenes)

    def score(self, obs, az, small_only=False):
        # No label, role, success flag, image ID or parent scene is an input.
        logits, features, layers = obs
        pred = logits.argmax(1)
        order = np.argsort(-logits.numpy(), axis=1, kind="stable")[:, :2]
        angle = torch.from_numpy(bins(az))
        results = {}
        for suffix in ("_512",) if small_only else ("", "_512"):
            h = self.head[suffix]
            results["csrd" + suffix] = self.csrd[suffix].score(features, pred, BATCH).numpy()
            results["aspect" + suffix] = h.score_coordinates(coordinates(h, layers), pred, angle).numpy()
            u = self.thesis.coords(to_numpy(layers), self.banks[suffix])
            results["aspect_soft" + suffix] = self.geometry.local(self.tables[suffix], u, order, az)["soft"]
        for k, v in results.items():
            check(v.shape == (len(az),) and np.isfinite(v).all(), k)
        return results


def exact_panel(tag, images, obs, panel):
    meta = read(a.path(SEED, tag).with_suffix(".json"))
    check(hash_array(images) == meta["pixels"], (tag, "pixels"))
    raw = obs[0]
    check(np.array_equal(raw.argmax(1).numpy(), panel["pred"]), (tag, "predictions"))
    np.testing.assert_array_equal(raw.numpy(), panel["z"])
    return dict(tag=tag, pixels=meta["pixels"], base=meta["sha256"])


def normal_replay(d, enc, pace, gallery, assets, info):
    src, _ = old_normal(assets)
    val = {r["png_sha256"]: r for r in d.manifest()["records"] if r["model_split"] == "val"}
    rows = [val[h] for h in src["cal_hash"]]
    check(np.array_equal(src["cal_hash"], [r["png_sha256"] for r in info["cal"]]), "old calibration order")
    angle = azimuths(d, rows)
    np.testing.assert_allclose(angle % 360, src["cal_angle"] % 360, atol=1e-6)
    images = ordinary_images(d, rows)
    obs = capture(enc, images, pace, archived=True)
    scores = gallery.score(obs, angle)
    # r036 used batches of 32. Keep this historical diagnostic separate from r071 scoring.
    raw, _, layers = capture(enc, images, pace, archived=True, batch=C["historical_aspect_batch"])
    head = gallery.head[""]
    scores["aspect"] = head.score_coordinates(
        coordinates(head, layers), raw.argmax(1), torch.from_numpy(bins(angle))
    ).numpy()
    original = read(CS / "thresholds.json")["CSRD"]["threshold"]
    soft = assets.PLAN["models"][MODEL]["thresholds"]["layer_soft"]
    with np.load(AS / f"{MODEL}_scores.npz", allow_pickle=False) as f:
        early = f["cal_Aspect-Subspace"]
    np.testing.assert_allclose(scores["aspect"], early, **C["restoration"])
    reference = dict(csrd=original, aspect=cutoff(early, a.E["fpr"]), aspect_soft=soft)
    comparison = {}
    for k, expected in reference.items():
        actual = cutoff(scores[k], a.E["fpr"])
        np.testing.assert_allclose(actual, expected, **C["restoration"])
        comparison[k] = dict(original=expected, replayed=actual)
    print("200 historical normals, validation only:", comparison, flush=True)
    return comparison


def frozen():
    lock = read(LOCK)
    check(lock["signature"] == signature() and digest(STATE) == lock["gallery"], "frozen gallery")
    check(lock["r071"] == digest(z.OUT / "frozen.json") == C["original_lock"], "previous lock")
    for tag in ("cal", "cal17"):
        check(lock["files"][tag] == digest(path(tag)), tag)
    check(set(lock["limits"]["source"]) == set(SMALL), "source must not include original banks")
    return lock


def calibrate():
    cfg, info = original_sources()
    if LOCK.exists():
        frozen()
        print("Already frozen")
        return
    start = stamp()
    d = z.source_data()
    thesis, assets, geometry = weighted_module()
    enc = encoder(z.checked_model(), cfg, info)
    pace = d.Pace()
    state, summary = fit(d, enc, pace, cfg, assets, thesis)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".pt.part")
    torch.save(state, tmp)
    tmp.replace(STATE)
    gallery = Gallery(cfg, torch.load(STATE, map_location="cpu", weights_only=True), thesis, assets, geometry)
    previous = normal_replay(d, enc, pace, gallery, assets, info)
    files, limits = {}, {}
    for tag in ("cal", "cal17"):
        p = a.load(SEED, tag)
        records = d.records()["normal" if tag == "cal" else tag]
        ix = z.split(d)[tag]
        check(np.array_equal(ix, p["ids"]), "calibration IDs")
        x, y = z.load_clean(d, tag)
        check(np.array_equal(y.cpu().numpy(), p["label"]), "calibration labels")
        x = x.cpu().numpy()
        az = azimuths(d, [records[i] for i in ix])
        obs = capture(enc, x, pace)
        meta = exact_panel(tag, x, obs, p)
        scores = gallery.score(obs, az, small_only=tag == "cal17")
        if tag == "cal":
            limits["k"] = {k: cutoff(v, a.E["fpr"]) for k, v in scores.items()}
            limits["k1"] = {k: cutoff(v, a.E["secondary_fpr"]) for k, v in scores.items()}
        else:
            limits["source"] = {k: cutoff(v, a.E["fpr"]) for k, v in scores.items()}
        pack(path(tag), dict(**scores, az=az, ids=ix, pred=p["pred"]), meta)
        files[tag] = digest(path(tag))
        print(tag, len(az), list(scores), "peak", pace.maximum, flush=True)
    write(
        LOCK,
        dict(
            start=start,
            at=stamp(),
            signature=signature(),
            r071=C["original_lock"],
            gallery=digest(STATE),
            fit=summary,
            normal_replay=previous,
            limits=limits,
            files=files,
            peak=pace.maximum,
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),
            numpy=np.__version__,
        ),
    )
    frozen()
    print("Normal-only calibration frozen", digest(LOCK), flush=True)


def matched(d, normal, tag, p):
    x, v, side = input_for(d, normal, tag)
    check(side == read(a.path(SEED, tag).with_suffix(".json"))["inputs"], (tag, "original group"))
    selected = np.isin(v["ids"], p["ids"])
    for k, field in v.items():
        check(np.array_equal(field[selected], p[k]), (tag, k))
    return np.ascontiguousarray(x[selected])


def holdout_angles(d, panel):
    p = panel["normal"]
    az = azimuths(d, [d.records()["normal"][i] for i in p["ids"]])
    ext = panel["external"]
    rows = [d.external_records()[i] for i in ext["ids"]]
    for key, col in (("scene", "scene"), ("label", "idx"), ("serial", "serial")):
        check(np.array_equal(ext[key], [r[col] for r in rows]), ("external", key))
    external = np.array([float(r["az"]) % 360 for r in rows])
    ctx = d.PRIOR / MODEL / "context.npz"
    check(digest(ctx) == d.P["context"][MODEL], "azimuth context")
    with np.load(ctx, allow_pickle=False) as f:
        for key, arr in (("normal", az), ("external", external)):
            chosen = f["role"] == key
            check(np.array_equal(f["ids"][chosen], np.arange(chosen.sum())), key)
            np.testing.assert_allclose(arr, f["az"][chosen][panel[key]["ids"]] % 360, atol=1e-6)
    return az, external


def load_group(tag, base):
    expected = dict(
        tag=tag, base=digest(a.path(SEED, tag)), pixels=read(a.path(SEED, tag).with_suffix(".json"))["pixels"]
    )
    if tag not in ("cal", "cal17"):
        expected["cutoff"] = digest(LOCK)
    values = unpack(path(tag), expected)
    for field in ("ids", "pred"):
        check(np.array_equal(values[field], base[field]), (tag, field))
    keys = SMALL if tag == "cal17" else NAMES
    check(set(values) == set(keys) | {"ids", "az", "pred"}, (tag, "available detectors"))
    for k in (*keys, "az"):
        check(values[k].shape == base["ids"].shape and np.isfinite(values[k]).all(), (tag, k))
    return values


def evaluate():
    from base057 import source

    cfg, info = original_sources()
    frozen()
    d = source()
    thesis, assets, geometry = weighted_module()
    enc = encoder(z.checked_model(), cfg, info)
    pace = d.Pace()
    gallery = Gallery(cfg, torch.load(STATE, map_location="cpu", weights_only=True), thesis, assets, geometry)
    panel = a.available(SEED, False)
    normal = d.clean("normal")
    az, external = holdout_angles(d, panel)
    for tag in tags():
        start = time.monotonic()
        p = panel[tag]
        if path(tag).with_suffix(".json").exists():
            load_group(tag, p)
            print("verified", tag, flush=True)
            continue
        angle = external if tag == "external" else az[a.paired(p, panel["normal"])]
        x = matched(d, normal, tag, p)
        obs = capture(enc, x, pace)
        meta = exact_panel(tag, x, obs, p)
        scores = gallery.score(obs, angle)
        elapsed = round(time.monotonic() - start, 2)
        meta.update(
            cutoff=digest(LOCK),
            seconds=elapsed,
            peak=pace.maximum,
            max_gap={k: obj.max_gap for k, obj in gallery.csrd.items()},
        )
        pack(path(tag), dict(**scores, az=angle, ids=p["ids"], pred=obs[0].argmax(1).numpy()), meta)
        load_group(tag, p)
        print(tag, len(x), "peak", pace.maximum, "s", elapsed, flush=True)
    print("Complete", stamp(), "peak", pace.maximum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("calibrate", "evaluate"))
    args = parser.parse_args()
    z.setup(SEED)
    with threadpool_limits(1, user_api="blas"):
        if args.step == "calibrate":
            calibrate()
        else:
            evaluate()
