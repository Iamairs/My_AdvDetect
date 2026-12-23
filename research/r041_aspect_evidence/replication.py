"""Frozen-rule verification on two additional models. No new attacks or parameter search."""

import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml
from threadpoolctl import threadpool_limits

from common import (
    ROOT,
    DATA,
    HERE,
    CACHE,
    OUT,
    P,
    S,
    CFG,
    EPS,
    require,
    sha,
    verified,
    read_json,
    split,
    threshold,
    circular,
)
from prepare import MstarClassifier, Point, capture, shape, translated
from evidence import Library
from geometry import locals_for_grid, local
from evaluate import family, pct, auc, cut_for_roc
from self_reference import SELF
from decision import fold_array

FILE = HERE / "replication.yaml"
RULE = yaml.safe_load(FILE.read_text("utf8"))
SQRT = ROOT / RULE["data"]
DEST = OUT / "replication"
ROLES = P["roles"] + RULE["additional"]
METHODS = RULE["primary_comparison"] + RULE["controls"]


def input_images():
    linear = DATA / "conversion_manifest.json"
    path = SQRT / "conversion_manifest.json"
    require(sha(linear) == RULE["paired_linear"], linear)
    require(sha(path) == RULE["manifest"] == read_json(linear)["paired_sqrt_manifest_sha256"], path)
    original = {r["png_sha256"]: r for r in read_json(linear)["records"]}
    paired = {r["output"]: r for r in read_json(path)["records"]}
    src, _, ev, keep, old = verified(RULE["anchor"])
    other = {r["output"]: r for r in original.values()}
    require(len(other) == len(paired), "Ambiguous source image identities")

    def pixels(paths, scenes, tag):
        result = []
        for p, sc in zip(paths, scenes, strict=True):
            r = paired[p]
            require(
                all(
                    r[key] == other[p][key]
                    for key in ["source", "source_sha256", "class", "parent_scene", "model_split"]
                ),
                p,
            )
            require(r["parent_scene"] == sc and r["model_split"] == tag, p)
            f = SQRT / p
            require(sha(f) == r["png_sha256"], f)
            with Image.open(f) as im:
                result.append(np.asarray(im.convert("L")))
        return np.stack(result).astype("float32")[:, None] / 255

    refpaths = [original[h]["output"] for h in src["train_hash"][keep]]
    refsc = src["train_scene"][keep]
    ref = pixels(refpaths, refsc, "train")
    test = pixels(old["paths"], ev["scene"], "test")
    require(not np.intersect1d(refsc, ev["scene"]).size, "scene leakage")
    return ref, src["train_angle"][keep], refsc, test, ev, old["paths"], paired


def check_config(name, ev, paths, paired):
    spec = RULE["models"][name]
    root = ROOT / spec["archive"]
    index = root / "inputs.json"
    require(sha(index) == spec["inputs"], index)
    inp = read_json(index)
    require(inp["conversion_manifest_sha256"] == RULE["manifest"] and inp["split"] == "test", index)
    require(len(inp["samples"]) == len(paths), "size")
    for j, (r, k) in enumerate(zip(inp["samples"], paths, strict=True)):
        require(r["id"] == j and r["path"] == k and r["png_sha256"] == paired[k]["png_sha256"], k)
        require(
            inp["class_names"][r["label"]] == paired[k]["class"] and r["label"] == ev["label"][j], k
        )
    weights = ROOT / spec["classifier"]
    require(sha(weights) == inp["checkpoint_sha256"][name], weights)
    return weights, inp, root / name


def cached(path, name, role, inp, y, pred):
    d = path / role
    manifest = read_json(d / "manifest.json")
    require(
        manifest["model"] == name
        and manifest["checkpoint_sha256"] == inp["checkpoint_sha256"][name],
        d,
    )
    require(
        manifest["attack"] in inp["attacks"] and manifest["attack"]["name"] == role.split("_")[0], d
    )
    if role.endswith("_255"):
        require(manifest["epsilon_pixels"] == int(role.split("_")[1]), d)
    a = d / "adv_images.npy"
    b = d / "scores.npz"
    require(sha(a) == manifest["adv_sha256"] and sha(b) == manifest["scores_sha256"], d)
    pack = dict(np.load(b))
    require(
        np.array_equal(pack["sample_ids"], np.arange(len(y))) and np.array_equal(pack["labels"], y),
        d,
    )
    require(np.array_equal(pack["clean_predictions"], pred), d)
    require(np.array_equal(pack["attack_success"], (pred == y) & (pack["adv_predictions"] != y)), d)
    x = np.load(a)
    require(
        x.shape == (len(y), 1, 128, 128) and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1,
        d,
    )
    return x, pack, sha(d / "manifest.json")


def scores(obs, j, units):
    values = {
        k: obs[k][j]
        for k in ["original", "distance", "estimated", "view_late", "centered", "vote_only"]
    }
    peak = np.maximum(
        values["view_late"] / max(units["view_late"], EPS),
        values["centered"] / max(units["centered"], EPS),
    )
    values["deep_and_output"] = peak
    values["self_consensus"] = peak / (1 + peak) + values["vote_only"]
    return values


def scale_and_calibrate(clean, parts, scenes):
    cuts = []
    params = []
    for f, te in enumerate(parts):
        fit = parts[(f + 2) % 3]
        ca = parts[(f + 1) % 3]
        for a, b in [(fit, ca), (fit, te), (te, ca)]:
            require(not np.intersect1d(scenes[a], scenes[b]).size, "roles overlap")
        u = {k: np.quantile(clean[k][fit], SELF["quantile"]) for k in ["view_late", "centered"]}
        params.append(u)
        cuts.append({k: threshold(v) for k, v in scores(clean, ca, u).items()})
    return params, cuts


def predict(obs, parts, params, cuts):
    values = {k: np.empty(len(obs["pred"])) for k in METHODS}
    alarm = {k: np.empty(len(obs["pred"]), bool) for k in METHODS}
    for f, te in enumerate(parts):
        for k, z in scores(obs, te, params[f]).items():
            values[k][te] = z
            alarm[k][te] = z > cuts[f][k]
    return values, alarm


def load_bank():
    p = CACHE.parents[1] / "audit/normal_only/normal_detector.py"
    require(sha(p) == RULE["bank_module"], p)
    mod = importlib.util.spec_from_file_location("clean3_normal", p)
    obj = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(obj)
    return obj


def run(name, data, device, smoke=False):
    ref, angles, refsc, clean, ev, paths, paired = data
    ck, inp, root = check_config(name, ev, paths, paired)
    net = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    require(net.classes == inp["class_names"], name)
    taps = [Point(s, "fixed") for s in RULE["models"][name]["taps"]]
    if smoke:
        z, h = capture(net, taps, torch.from_numpy(ref[: P["batch"]]).split(P["batch"]), device)
        print(name, z.shape, [tuple(a.shape) for a in h], flush=True)
        return
    folder = DEST / name
    folder.mkdir(parents=True, exist_ok=True)
    source = load_bank()
    trainz, trainh = capture(net, taps, torch.from_numpy(ref).split(P["batch"]), device)
    bank = source.bank([q.numpy() for q in trainh], trainz, angles)
    table, _ = locals_for_grid(bank, refsc)
    # angle_estimate needs only the reference descriptors and angles.
    lib = Library(bank, shape(ref))
    parts = split(ev["scene"])
    protocol = {
        q.name: sha(q)
        for q in [
            FILE,
            HERE / "replication.py",
            HERE / "protocol.yaml",
            HERE / "self_reference.yaml",
            HERE / "prepare.py",
            HERE / "evidence.py",
        ]
    }
    protocol.update(
        checkpoint=sha(ck), bank=RULE["bank_module"], device=device, torch=str(torch.__version__)
    )
    print(name, "ref", len(ref), "groups", np.bincount(bank["groups"]), flush=True)

    def observe(x):
        a = torch.from_numpy(x)
        z, h = capture(net, taps, a.split(P["batch"]), device)
        raw = [q.numpy() for q in h]
        features = source.coords(raw, bank)
        views = translated(net, taps, a, device, bank)
        q = views["views"].astype(float)
        delta = z.astype(float) - q.mean(1)
        delta -= delta.mean(1, keepdims=True)
        e = np.mean((features[2] - views["mean2"]) ** 2, axis=1)
        pred = z.argmax(1)
        vote = (q.argmax(2) != pred[:, None]).all(1) & (q.mean(1).argmax(1) != pred)
        order = np.argsort(-z, axis=1, kind="stable")[:, :2]
        orig = local(table, features, order, ev["az"])
        _, post, _ = lib.angle_estimate(shape(x))
        est = post.argmax(1) * CFG["grid"]
        unknown = local(table, features, order, est)
        if x is clean:
            check = source.scores(bank, raw, z, ev["az"])["layer_soft"]
            require(
                np.allclose(orig["soft"], check, atol=1e-8, rtol=1e-8), "original implementation"
            )
        return dict(
            pred=pred,
            original=orig["soft"],
            distance=orig["distance"],
            estimated=unknown["soft"],
            estimated_az=est,
            centered=np.sum(delta**2, axis=1),
            view_late=e,
            vote_only=vote.astype(float),
        )

    y = ev["label"]
    rows = []
    for role in ROLES:
        start = time.monotonic()
        if role == "normal":
            x = clean
            identity = RULE["manifest"]
        else:
            x, pack, identity = cached(root, name, role, inp, y, normal["pred"])
        file = folder / f"{role}.npz"
        record = file.with_suffix(".json")
        meta = {"protocol": protocol, "data": identity}
        prior = read_json(record) if record.exists() else {}
        if prior.get("origin") == meta and file.exists() and sha(file) == prior["sha256"]:
            obs = dict(np.load(file))
        else:
            obs = observe(x)
            np.savez(file, **obs)
            record.write_text(json.dumps(dict(origin=meta, sha256=sha(file)), indent=2), "utf8")
        print(name, role, round(time.monotonic() - start, 1), flush=True)
        if role == "normal":
            normal = obs
            params, cuts = scale_and_calibrate(obs, parts, ev["scene"])
            neg, fp = predict(obs, parts, params, cuts)
            ok = obs["pred"] == y
            folds = fold_array(len(y), parts)
            pd.DataFrame(
                [
                    dict(fold=f, scale_deep=p["view_late"], scale_output=p["centered"], **cuts[f])
                    for f, p in enumerate(params)
                ]
            ).to_csv(folder / "calibration.csv", index=False)
            np.savez(
                folder / "roles.npz",
                fold=folds,
                scene=ev["scene"],
                label=y,
                az=ev["az"],
                refscene=refsc,
            )
            continue
        values, alarm = predict(obs, parts, params, cuts)
        good = ok & (obs["pred"] != y)
        archived = pack["attack_success"]
        joint = good & archived
        for k, z in values.items():
            target = alarm[k]
            threshold5 = cut_for_roc(neg[k])
            rows.append(
                dict(
                    model=name,
                    method=k,
                    attack=role,
                    group="bim" if role in RULE["additional"] else family(role),
                    n=len(y),
                    pos=good.sum(),
                    wrong=(~ok).sum(),
                    tp=target[good].sum(),
                    fp=fp[k].sum(),
                    wrong_fp=fp[k][~ok].sum(),
                    fpr=pct(fp[k]),
                    fpr_wrong=pct(fp[k][~ok]),
                    fpr_right=pct(fp[k][ok]),
                    tpr=pct(target[good]),
                    auc=auc(neg[k], z[good]),
                    tpr5=pct(z[good] > threshold5),
                    fpr5=pct(neg[k] > threshold5),
                    tpr_all=pct(target),
                    auc_all=auc(neg[k], z),
                    gained=(good & target & ~alarm["original"]).sum(),
                    lost=(good & ~target & alarm["original"]).sum(),
                    archived=archived.sum(),
                    changed=(obs["pred"] != pack["adv_predictions"]).sum(),
                    shared=joint.sum(),
                    tpr_shared=pct(target[joint]),
                    angle15=pct(circular(obs["estimated_az"][good], ev["az"][good]) <= 15),
                    normal_angle15=pct(circular(normal["estimated_az"], ev["az"]) <= 15),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() and not smoke else "cpu"
    with threadpool_limits(1, user_api="blas"):
        data = input_images()
        for name in [k for k in sys.argv[1:] if not k.startswith("--")] or list(RULE["models"]):
            run(name, data, device, smoke)
    files = [DEST / name / "metrics.csv" for name in RULE["models"]]
    if not smoke and all(f.exists() for f in files):
        q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        q.to_csv(OUT / "replication.csv", index=False)
        report = q.groupby(["model", "group", "method"])[RULE["report"]].mean()
        report.to_csv(OUT / "replication_summary.csv")
        print(report.loc[(slice(None), "primary", slice(None)), :].round(4).to_string())
