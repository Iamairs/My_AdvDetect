"""One-step regional interventions. Labels, attack metadata and DSS scores enter only offline."""
import argparse
import math
import time

import numpy as np
import torch

from base057 import (
    P, M, RUN, S, EVAL, TAGS, OUT, DEV, HEAD, source, checked_model, load_group, check,
    read, digest, signature, paced, write,
)
from blocks057 import K, C, GRID, B, full_pass, suffix, layout, views, pick, tokens, substitute
from train057 import RECORD, predict_ridge, load_fit
from advdetect.detectors.baselines.dss_repair import input_gradient
from readout056 import select_features, decision, threshold, scan

GROUPS = ["normal", *TAGS, *P["controls"]]
SPATIAL = ["occlude", "error", "replace", "masked_error", "masked_replace", "mean_error", "mean_replace"]
METHODS = [*EVAL["methods"], *EVAL["controls"], *("signed_" + s for s in SPATIAL)]


def chosen_tile(net, h, z):
    # Auxiliary: one of the same 16 blocks, chosen before any predictions.
    z2, grad = input_gradient(lambda u: suffix(net, u), h)
    check(torch.equal(z, z2) and torch.isfinite(grad).all(), "gradient forward mismatch")
    flat = grad.flatten(1)
    k = math.ceil(flat.shape[1] * M["ratio_signed"])
    cutoff = flat.kthvalue(k, dim=1).values
    low = (flat <= cutoff[:, None]).view_as(grad).sum(1).flatten(1)
    by_tile = low[:, layout(h.device)[0]].sum(2)
    return by_tile.argmax(1), by_tile


@torch.no_grad()
def probe(net, predictor, x, h):
    """Scoring core. One image per row, no clean counterpart, neighbors, labels or class routing."""
    check(not x.requires_grad and not h.requires_grad, "offline observations only")
    check(not net.training and not predictor.training, "frozen networks only")
    result = {}
    all_pred = []
    for row, loc, idx, ctx, masked in views(net, x, RUN["region_batch"]):
        complete = h[row]
        y = pick(tokens(complete), idx)
        pred = predictor(ctx, loc).clamp_min(0)
        all_pred.append(pred)
        result.setdefault("z_occlude", []).append(suffix(net, masked))
        for key, alt in [("", pred), ("masked_", pick(tokens(masked), idx)), ("mean_", predictor.mean[idx])]:
            result.setdefault(key + "error", []).append((y - alt).square().mean((1, 2)))
            mixed = substitute(complete, idx, alt)
            result.setdefault("z_" + key + "replace", []).append(suffix(net, mixed))
    rows = {k: torch.cat(v).unflatten(0, (len(x), K)) for k, v in result.items()}
    # An offline check of how well a classifier using just the inferred sites would do.
    idx = layout(x.device)[0].flatten()[None, :].expand(len(x), -1)
    assembled = substitute(h, idx, torch.cat(all_pred).view(len(x), GRID**2, C))
    rows["assembled"] = suffix(net, assembled)
    return rows


def aggregate(raw, ridge):
    z = raw["initial"].astype(np.float64)
    g = raw["tile"]
    base = {}
    for name in SPATIAL:
        if name.endswith("error"):
            per_tile = raw[name].astype(np.float64)
        else:
            per_tile = np.square(raw["z_" + name] - z[:, None, :]).mean(-1)
        check(per_tile.shape == (len(z), K), "tiling")
        base[name] = per_tile.mean(1)
        base["signed_" + name] = per_tile[np.arange(len(z)), g]
    base["ridge"] = np.square(raw["deep"] - predict_ridge(ridge, raw["mid"])).mean(1)
    largest = np.sort(z, axis=-1)
    base["margin"] = largest[:, -2] - largest[:, -1]
    return base


def identity(tag):
    return dict(tag=tag, reference=HEAD["input_packs"][tag], trained=digest(RECORD),
                inputs=digest(OUT/"inputs.json"), source=signature("score057.py"))


def path(tag):
    return OUT / "probes" / (tag + ".npz")


def load(tag):
    return source().read_pack(path(tag), identity(tag))


def read_scores(tag):
    a = load(tag)
    return {k: a[k] for k in ["ids", "fold", "scene", "label", "pred", "success", *METHODS]}


def eligible(tag, a):
    if tag == "normal":
        return np.ones(len(a["fold"]), dtype=bool)
    return a["fold"] == S["test"]


@torch.no_grad()
def extract(net, predictor, images, ref, keep, pace):
    arrays = {}
    bs = RUN["original_batch"]
    for i in range(0, len(images), bs):
        sl = slice(i, i+bs)
        if not keep[sl].any():
            continue
        with paced(pace):
            x = torch.from_numpy(np.array(images[sl])).to(DEV)
            h, z, mid, deep = full_pass(net, x)
            expected = ref["initial"][sl]
            check(np.array_equal(z.cpu().numpy(), expected), ("unmasked logits changed", i))
            tile, counts = chosen_tile(net, h, z)
            j = torch.as_tensor(keep[sl], device=DEV)
            obs = probe(net, predictor, x[j], h[j])
            values = dict(initial=z[j], mid=mid[j], deep=deep[j], tile=tile[j], grad_counts=counts[j], **obs)
            for name, v in values.items():
                arrays.setdefault(name, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in arrays.items()}


def capture(d, net, predictor, ridge, normal, tag, pace):
    p = path(tag)
    if p.exists() and p.with_suffix(".json").exists():
        return load(tag)
    start = time.monotonic()
    rest = pace.rest
    images, ref = load_group(d, normal, tag)
    keep = eligible(tag, ref)
    raw = extract(net, predictor, images, ref, keep, pace)
    # Store the three per-block errors separately from their means.
    base = aggregate(raw, ridge)
    for k in SPATIAL:
        if k.endswith("error"):
            raw["tiles_" + k] = raw.pop(k)
    check(set(base) == set(METHODS) - {"dss"}, "method list")
    check(all(np.isfinite(x).all() for x in [*raw.values(), *base.values()]), "finite")
    meta = {k: ref[k][keep] for k in ["ids", "fold", "scene", "label", "success", "pred"]}
    check(np.array_equal(meta["pred"], raw["initial"].argmax(1)), "group alignment")
    if tag == "external":
        meta["serial"] = ref["serial"][keep]
    base["dss"] = decision(select_features(ref, norm="l1_l2"), HEAD["parameters"])[keep]
    rows = {**meta, **raw, **base}
    info = dict(**identity(tag), count=len(rows["ids"]), peak_C=pace.maximum,
                seconds=time.monotonic()-start, rest=pace.rest-rest)
    d.store_pack(p, rows, info)
    print("saved", tag, info["count"], "time %.1f s; rest %.1f s; peak %s C" %
          (info["seconds"], info["rest"], info["peak_C"]), flush=True)
    return rows


def note(tag, rows, normal):
    cal = normal["fold"] == S["calibration"]
    test = normal["fold"] == S["test"]
    keep = rows["fold"] == S["test"]
    if tag in TAGS:
        keep &= rows["success"]
    result = {}
    for k in METHODS:
        cut = threshold(normal[k][cal], EVAL["alpha"])
        fixed = scan(normal[k][test], EVAL["alpha"])
        result[k] = [int((rows[k][keep] > x).sum()) for x in (cut, fixed)]
    write(OUT / "provisional" / (tag+".json"), dict(n=int(keep.sum()), counts=result))
    print("counts (calibration / same FP)", tag, int(keep.sum()),
          {k: result[k] for k in EVAL["methods"] + ["masked_replace", "mean_replace"]}, flush=True)


def main(tags):
    d = source()
    net = checked_model()
    predictor, ridge = load_fit()
    normal = d.clean("normal")
    pace = d.Pace()
    n = capture(d, net, predictor, ridge, normal, "normal", pace)
    note("normal", n, n)
    for tag in tags:
        if tag != "normal":
            a = capture(d, net, predictor, ridge, normal, tag, pace)
            note(tag, a, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="*")
    args = parser.parse_args()
    check(set(args.groups) <= set(GROUPS), "unknown input group")
    main(args.groups or GROUPS)
