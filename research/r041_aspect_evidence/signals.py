"""Freeze normal-only reference geometry and compute held-out scores for each condition."""

import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from common import (
    P,
    S,
    CFG,
    CONFIG,
    OUT,
    OLD,
    MODELS,
    EPS,
    HERE,
    read_json,
    require,
    sha,
    verified,
    layout,
    circular,
)
from evidence import Library, view_scores, fusion
from geometry import blind_controls


def inputs(name):
    src, bank, ev, keep, old = verified(name)
    meta = read_json(OUT / f"{name}_views.json")
    file = OUT / f"{name}_views.npz"
    require(sha(file) == meta["sha256"] and sha(CONFIG) == meta["protocol"], name)
    views = dict(np.load(file))
    ids, roles = layout(ev)
    require(np.array_equal(ids, views["ids"]), "feature index")
    m = len(src["cal_angle"])
    x = []
    for i in range(3):
        cal = (src[f"cal{i}"] - bank[f"mean{i}"]) @ bank[f"proj{i}"]
        x.append(np.vstack([cal, old[f"x{i}"], views[f"x{i}"]]))
    logits = np.vstack([src["cal_logits"], old["logits"], views["logits"]])
    order = np.argsort(-logits, axis=1, kind="stable")
    angle = np.r_[src["cal_angle"], ev["az"][ids]]
    return ev, bank, ids, roles, m, x, logits, order, angle, views


def azimuth_tests(lib, x, g, order, az, linked):
    proposals = order[:, :2]
    first, like, nearest = lib.angle_estimate(g)
    bins = np.arange(lib.bins) * CFG["grid"]
    mode = bins[like.argmax(1)]
    prior = lib.bank["groups"][nearest]

    def score(a):
        return lib.score(x, proposals, a)["original"].min(1)

    out = dict(estimated=score(mode), shape_nn=score(first))
    # Weighted averaging over distinct angular hypotheses from the image alone.
    top = np.zeros((len(g), S["angles"]))
    weight = np.zeros_like(top)
    temp = like.copy()
    for j in range(top.shape[1]):
        top[:, j] = bins[temp.argmax(1)]
        weight[:, j] = temp.max(1)
        temp[circular(top[:, j, None], bins) < 2 * S["angle_bandwidth"]] = 0
    w = weight / np.maximum(weight.sum(1, keepdims=True), EPS)
    columns = [lib.score(x, proposals, theta)["original"] for theta in top.T]
    out["marginalized"] = np.sum(np.stack(columns, axis=2) * w[:, None, :], axis=2).min(1)
    likely = lib.score(x, np.column_stack([proposals, prior]), mode)["original"]
    out["estimated_augmented"] = likely.min(1)
    out["estimated_all"] = lib.score(x, order, mode)["original"].min(1)
    # Same noise realization for an image and all its paired versions.
    draw = np.random.default_rng(S["jitter_seed"]).normal(size=linked.max() + 1)[linked]
    for sigma in S["error_degrees"]:
        if sigma == 0:
            continue
        noisy = (az + sigma * draw) % 360
        logpost = np.log(like + EPS) - 0.5 * (circular(noisy[:, None], bins) / sigma) ** 2
        adjusted = bins[logpost.argmax(1)]
        out[f"jitter{sigma}"] = score(noisy)
        out[f"posterior{sigma}"] = score(adjusted)
    return out, dict(mode=mode, shape_nn=first, ref_class=prior, concentration=like.max(1))


def run(name):
    ev, bank, ids, roles, m, x, logits, order, angle, v = inputs(name)
    print(name, "inputs verified", flush=True)
    lib = Library(bank, v["ref"])
    g = v["shape"]
    detailed = lib.score(x, order[:, :2], angle, g)
    out = {k: z.min(1) for k, z in detailed.items()}
    err = float(
        abs(out["original"][m : m + ev["layer_soft"].size] - ev["layer_soft"].ravel()).max()
    )
    require(err < 1e-9, "frozen replay")
    require(
        np.allclose(out["hard3"][m : m + ev["B"].size], ev["B"].ravel(), atol=1e-10), "hard replay"
    )
    rest = lib.score(x, order[:, 2:], angle)["original"]
    byrank = np.column_stack([detailed["original"], rest])
    for k in S["candidates"]:
        tag = "allclasses" if k == order.shape[1] else f"top{k}"
        if k != 2:
            out[tag] = byrank[:, :k].min(1)
    out.update(view_scores(x, logits, v["views"], [v[f"mean{i}"] for i in range(3)], v["spread"]))
    inferred, knn, md = blind_controls(bank, x, order[:, :2])
    out["inferred"] = lib.score(x, order[:, :2], inferred)["original"].min(1)
    out.update(knn=knn, class_md=md)
    with np.load(OLD / f"{name}_scores.npz") as old:
        for key in ["distance", "original", "inferred", "top1", "knn", "class_md"]:
            require(np.allclose(out[key][: len(old[key])], old[key], atol=1e-9, rtol=0), key)
    print(name, "replay", err, flush=True)
    blind, info = azimuth_tests(lib, x, g, order, angle, np.r_[np.arange(m), m + ids])
    out.update(blind)
    info["inferred"] = inferred
    candidate = lib.score(x, info["ref_class"][:, None], angle)["original"][:, 0]
    out["augmented"] = np.minimum(out["original"], candidate)
    for key in [
        "original",
        "joint",
        "conditional",
        "allclasses",
        "estimated",
        "estimated_all",
        "estimated_augmented",
        "augmented",
        "inferred",
        "distance",
        "marginalized",
    ]:
        out[key + "_view"] = fusion(out[key], out["view"], m)
    out["original_relative"] = fusion(out["original"], out["relative_view"], m)
    for key, score in out.items():
        require(np.isfinite(score).all() and score.min() >= 0, key)
    # All rule parameters above were fixed before any use of evaluation labels.
    paths = [OUT / f"{name}_{tag}.npz" for tag in ["scores", "info"]]
    np.savez(paths[0], **{k: z[m:] for k, z in out.items()})
    extra = dict(
        **info,
        byrank=byrank,
        order=order,
        raw=detailed["distance"],
        joint=detailed["joint"],
        distribution=logits,
        view_vote=v["views"].argmax(2),
    )
    np.savez(paths[1], **{k: z[m:] for k, z in extra.items()}, ids=ids)
    manifest = dict(
        model=name,
        replay_error=err,
        settings=sha(CONFIG),
        scaling={k: float(np.median(z[:m])) for k, z in out.items()},
        hashes={
            p.name: sha(p)
            for p in [
                *paths,
                HERE / "signals.py",
                HERE / "evidence.py",
                HERE / "common.py",
                OUT / f"{name}_views.npz",
            ]
        },
    )
    (OUT / f"{name}_scores.json").write_text(json.dumps(manifest, indent=2), "utf8")
    print(name, "scored", len(out), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in sys.argv[1:] or MODELS:
            run(name)
