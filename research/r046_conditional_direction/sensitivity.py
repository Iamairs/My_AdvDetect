"""Secondary 4/255 check. Preserve the primary 8/255 decision and its calibration."""

import argparse
import time
import numpy as np
import pandas as pd
import torch
import yaml

from capture import (S, current, extract, identity, inputs, save, scores_for, seed_for)
from denoise import load_denoiser
from intervals046 import draws, interval, ratio
from metrics046 import score, thresholds, mean, cutoff, table
from study import (P, OUT, HERE, TAGS, MODELS, Pace, classifier, clean, digest, read, require, read_pack)
from variance import variance_table

ALT = yaml.safe_load((HERE / "sensitivity.yaml").read_text("utf-8"))
LEVEL = ALT["level"]
DEST = OUT / f"secondary_{LEVEL}"
require(ALT["models"] == MODELS and set(ALT["roles"]) == set(["normal", "external", "cal17", *TAGS]),
        "secondary conditions")


def get(name, role):
    path = DEST / name / (role + ".npz")
    meta = identity(name, role, LEVEL, S["repeats"], seed_for(role))
    meta["secondary"] = digest(HERE / "sensitivity.yaml")
    return path, meta


def capture(names):
    torch.set_num_threads(2)
    selection = read(OUT / "selection.json")
    require(LEVEL in selection["eligible"] and LEVEL != selection["chosen"], "secondary level")
    model, normal = load_denoiser(LEVEL), clean("normal")
    pace = Pace()
    for name in names:
        net = classifier(name)
        for role in ALT["roles"]:
            path, info = get(name, role)
            if current(path, info):
                continue
            start = time.monotonic()
            a, ctx = inputs(name, role, normal)
            values = extract(net, model, a, ctx["ids"], S["repeats"], seed_for(role), pace)
            ref = scores_for(name, role)
            for key in ("pred", "runner_up", "logits"):
                require(np.array_equal(ref[key], values[key]), (name, role, key))
            pack = dict(values, **{k: v for k, v in ctx.items() if k != "pred"})
            save(path, pack, info, time.monotonic()-start, pace)
            del a
        del net


def summarize(names):
    cells, rows, compare = [], [], []
    for name in names:
        d = {k: read_pack(*get(name, k)) for k in ALT["roles"]}
        first = {k: scores_for(name, k) for k in ALT["roles"]}
        a, ext, ref = d["normal"], d["external"], d["cal17"]
        ok = a["pred"] == a["label"]
        slope_info = variance_table(a, LEVEL, reference=variance_table(ref, LEVEL)[0])[0]
        w = draws(a["scene"])
        _, scene = np.unique(a["scene"], return_inverse=True)
        for method in ALT["methods"]:
            limit = thresholds(a, method)
            original = thresholds(first["normal"], method)
            hit = score(a, method) > limit[a["fold"]]
            ext_hit = score(ext, method) > limit[ext["fold"]]
            dest = []
            for tag in TAGS:
                x = d[tag]
                pos, ids = x["success"], x["ids"]
                require(np.array_equal(pos, first[tag]["success"]), tag)
                z = score(x, method)
                flag = z > limit[x["fold"]]
                primary = score(first[tag], method) > original[x["fold"]]
                delta = flag[pos].astype(float)-primary[pos].astype(float)
                roc = cutoff(score(a, method)[ids], False)
                cells.append(dict(model=name, method=method, tag=tag, n=pos.sum(), alarms=flag[pos].sum(),
                                  tpr=mean(flag[pos]), roc5=mean(z[pos] > roc), primary=mean(primary[pos]),
                                  delta=mean(delta)))
                dest.append(ratio(delta, scene[ids][pos], w))
            low, high = interval(np.mean(dest, 0))
            part = cells[-len(TAGS):]
            average = lambda col: np.mean([r[col] for r in part])
            rows.append(dict(model=name, method=method, sigma=LEVEL, eight=average("tpr"),
                             roc5=average("roc5"), primary=average("primary"), diff=average("delta"),
                             low=low, high=high, normal=mean(hit), wrong=mean(hit[~ok]), external=mean(ext_hit),
                             class_max=max(mean(hit[a["label"] == y]) for y in np.unique(a["label"])),
                             flip_correct=mean(~a["same_top"][ok]), pair=mean(a["same_pair"]),
                             mean_standard=slope_info["scale_factor"], variance_gain=slope_info["gain_raw"],
                             scaled_gain=slope_info["gain_scaled"]))
        methods = ["standard", "proj"]
        flags = {k: thresholds(a, k) for k in methods}
        diffs, boots = [], []
        for tag in TAGS:
            x = d[tag]
            sel = x["success"]
            stand, proj = [(score(x,k) > flags[k][x["fold"]])[sel] for k in methods]
            delta = stand.astype(float) - proj.astype(float)
            diffs.append(mean(delta))
            boots.append(ratio(delta, scene[x["ids"][sel]], w))
        lo, hi = interval(np.mean(boots, 0))
        compare.append(dict(model=name, delta=np.mean(diffs), low=lo, high=hi))
    target = OUT if names == MODELS else DEST
    table("secondary_metrics", cells, target)
    table("secondary_intervals", compare, target)
    df = table("secondary_summary", rows, target)
    print(df[df.method.isin(["standard", "proj"])].round(5).to_string(index=False))
    print(pd.DataFrame(compare).round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        capture(args.models)
    summarize(args.models)
