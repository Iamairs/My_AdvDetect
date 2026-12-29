"""一次提取三层均值。正常阶段和评测阶段完全分开，原样核对 r071 的入选记录。"""

from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
PREV = ROOT / P["legacy"]
sys.path.insert(0, str(PREV))
import legacy071 as l  # noqa: E402
from legacy071 import a, z, check, digest, read, write, SEED, stamp, pack, unpack  # noqa: E402, F401

G = P["gallery"]
Q = P["projection"]
E = P["evaluation"]
BIND = P["bindings"]
FROZEN = OUT / "frozen.json"
TESTS = [*a.DIRECT, *sum(a.TRANSFER.values(), [])]
TAGS = [*E["controls"], *TESTS]


def archive():
    for name, sha in BIND.items():
        check(digest((PREV if name.endswith((".py", ".yaml")) else l.OUT) / name) == sha, name)
    cfg, info = l.original_sources()
    l.frozen()
    check(l.GRID == Q["grid"] and E["controls"] == a.CONTROLS, "old protocol")
    return cfg, info


def where(tag):
    return OUT / "features" / (tag + ".npz")


def sign():
    return {p: digest(HERE / p) for p in ("protocol.yaml", "features072.py", "study072.py")}


def put(tag, values, meta):
    pack(where(tag), values, dict(**meta, input_code=digest(HERE / "features072.py")))


def get(tag):
    return unpack(where(tag), dict(tag=tag, input_code=digest(HERE / "features072.py")))


def blocks(values):
    return [values[f"x{i}"] for i in range(3)]


def raw(levels):
    return {f"x{i}": v.numpy() for i, v in enumerate(levels)}


def original_pca():
    state = torch.load(l.HEAD / "head.pt", map_location="cpu", weights_only=True)
    return [(d["mean"].numpy(), d["basis"].numpy(), d["std"].numpy()) for d in state["pca"]]


def project(raw, pca):
    return np.column_stack([((x - mu) @ basis) / std for x, (mu, basis, std) in zip(raw, pca, strict=True)])


def check_anchor(samples, tag, name):
    q = a.load(SEED, tag)
    old = l.load_group(tag, q)
    for key in ("pred", "ids", "az"):
        np.testing.assert_array_equal(samples[key], old[key])
    state = (
        torch.load(l.HEAD / "head.pt", map_location="cpu", weights_only=True)
        if name == "aspect"
        else torch.load(l.STATE, map_location="cpu", weights_only=True)["early"]
    )
    head = l.AspectDetector(None, state)
    co = l.coordinates(head, [torch.from_numpy(v) for v in blocks(samples)])
    score = head.score_coordinates(
        co, torch.from_numpy(samples["pred"]), torch.from_numpy(l.bins(samples["az"]))
    )
    np.testing.assert_allclose(score.numpy(), old[name], rtol=1e-10, atol=1e-10)


def capture_panel(tag, p, x, enc, pace):
    observed = l.capture(enc, x, pace)
    meta = l.exact_panel(tag, x, observed, p)
    prior = l.load_group(tag, p)
    check(digest(l.path(tag)) == read(l.OUT / "replay.json")["observations"][tag], "original replay")
    values = dict(**raw(observed[2]), az=prior["az"], pred=observed[0].argmax(1).numpy(), ids=p["ids"])
    put(tag, values, meta)
    return get(tag)


def normal():
    cfg, info = archive()
    d = z.source_data()
    z.setup(SEED)
    check(not FROZEN.exists(), "already frozen")
    enc = l.encoder(z.checked_model(), cfg, info)
    pace = d.Pace()
    m = z.manifest(d)
    verified = l.read_fit(SEED, d)
    check(verified["split"] == m, "detector split")
    rows = sorted(
        (r for r in d.manifest()["records"] if r["model_split"] == "train"), key=lambda r: r["output"]
    )
    check(len(rows) == 2334, "full set")
    check(
        set(r["parent_scene"] for r in rows).isdisjoint(m["cal"]["scenes"] + m["normal"]["scenes"]), "leakage"
    )
    labels = np.array([d.manifest()["class_to_index"][r["class"]] for r in rows])
    full = l.ordinary_images(d, rows)
    az = l.azimuths(d, rows)
    # Historical 32-image capture, matching the original r037 PCA coordinates.
    obs = l.capture(enc, full, pace, archived=True, batch=l.C["historical_aspect_batch"])
    values = dict(**raw(obs[2]), az=az, label=labels, scene=np.array([r["parent_scene"] for r in rows]))
    for x, (mu, _, _) in zip(blocks(values), original_pca(), strict=True):
        np.testing.assert_allclose(x.astype(float).mean(0), mu, rtol=0, atol=1e-12)
    put("train", values, dict(tag="train", pixels=z.hash_array(full)))
    print("Verified historical PCA and 2334 references", np.bincount(labels), flush=True)
    xx, y = z.load_clean(d, "fit")
    x = xx.cpu().numpy()
    rows = [d.records()["fit"][i] for i in m["fit"]["ids"]]
    angle = l.azimuths(d, rows)
    check(
        z.hash_array(x) == verified["fit_pixels"] and z.hash_array(angle) == l.frozen()["fit"]["angles"],
        "r071 512",
    )
    obs = l.capture(enc, x, pace)
    values = dict(
        **raw(obs[2]), az=angle, label=y.cpu().numpy(), scene=np.array([r["parent_scene"] for r in rows])
    )
    put("original512", values, dict(tag="original512", pixels=z.hash_array(x)))
    p = a.load(SEED, "cal")
    xx, y = z.load_clean(d, "cal")
    np.testing.assert_array_equal(p["label"], y.cpu().numpy())
    np.testing.assert_array_equal(m["cal"]["ids"], p["ids"])
    samples = capture_panel("cal", p, xx.cpu().numpy(), enc, pace)
    for k in ("aspect", "aspect_512"):
        check_anchor(samples, "cal", k)
    write(
        OUT / "normal.json",
        dict(
            at=stamp(),
            inputs={t: digest(where(t)) for t in ("train", "original512", "cal")},
            model=z.INFO["weight"],
            data=z.INFO["digest"],
            peak=pace.maximum,
            source=digest(HERE / "features072.py"),
            original=BIND,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            numpy=np.__version__,
        ),
    )
    print("Calibration features checked", len(samples["pred"]), "peak", pace.maximum, flush=True)


def verified_normal():
    meta = read(OUT / "normal.json")
    check(meta["source"] == digest(HERE / "features072.py") and meta["original"] == BIND, "input binding")
    for name, sha in meta["inputs"].items():
        check(digest(where(name)) == sha, name)
    return meta


def lock():
    out = read(FROZEN)
    check(
        out["source"] == sign() and out["normal"] == digest(OUT / "normal.json"),
        "configuration or fit changed",
    )
    verified_normal()
    check(out["calibration"] == digest(OUT / "calibration.npz"), "calibration scores")
    return out


def evaluate():
    from base057 import source

    lock()
    cfg, info = archive()
    d = source()
    z.setup(SEED)
    enc = l.encoder(z.checked_model(), cfg, info)
    pace = d.Pace()
    panel = a.available(SEED, False)
    normal = d.clean("normal")
    inputs = {}
    for tag in TAGS:
        p = panel[tag]
        if where(tag).with_suffix(".json").exists():
            samples = get(tag)
            check(read(where(tag).with_suffix(".json"))["base"] == digest(a.path(SEED, tag)), tag)
        else:
            x = l.matched(d, normal, tag, p)
            samples = capture_panel(tag, p, x, enc, pace)
        for k in ("aspect", "aspect_512"):
            check_anchor(samples, tag, k)
        if tag != "external":
            match = a.paired(p, panel["normal"])
            np.testing.assert_array_equal(samples["az"], get("normal")["az"][match])
        inputs[tag] = digest(where(tag))
        print(tag, len(p["ids"]), "checked", pace.maximum, flush=True)
    write(OUT / "evaluation.json", dict(at=stamp(), inputs=inputs, freeze=digest(FROZEN), peak=pace.maximum))


def verified_evaluation():
    lock()
    meta = read(OUT / "evaluation.json")
    check(meta["freeze"] == digest(FROZEN) and list(meta["inputs"]) == TAGS, "freeze")
    for name, sha in meta["inputs"].items():
        check(digest(where(name)) == sha, name)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("normal", "evaluate"))
    if p.parse_args().step == "normal":
        normal()
    else:
        evaluate()
