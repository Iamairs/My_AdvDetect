"""Archive-size prediction audit and common-success comparison across six models."""

import numpy as np
import pandas as pd
import yaml
import torch
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, P, PLAN, MODELS, require, split, sha, read_json, SUP
from prepare import MstarClassifier, Point, capture
from replication import (
    RULE,
    ROLES,
    DEST,
    check_config,
    input_images,
    load_bank,
    cached,
    scale_and_calibrate,
    predict,
)
from evaluate import inputs, pct
from decision import fold_array
from response import zero_mean


def report(name, role, z, ref, now, y, ok, flag, flag0, batch):
    p = z.argmax(1)
    require(np.array_equal(ref, p), f"archived predictions {name}/{role}")
    changed = p != now
    valid = ok & (now != y)
    legacy = ok & (p != y)
    shared = valid & legacy
    gap = np.diff(np.sort(z, axis=1)[:, -2:], axis=1).ravel()
    return dict(
        model=name,
        attack=role,
        n=len(y),
        legacy_batch=batch,
        archived=legacy.sum(),
        current=valid.sum(),
        changed=changed.sum(),
        common=shared.sum(),
        max_gap=gap[changed].max() if changed.any() else 0.0,
        tpr16=pct(flag[valid]),
        tpr_old=pct(flag0[legacy]),
        common16=pct(flag[shared]),
        common_old=pct(flag0[shared]),
        alarm_changed=(flag != flag0).sum(),
        same_changed=((flag != flag0) & shared).sum(),
    )


def main_set(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    path = OUT / f"{name}_legacy.npz"
    note = read_json(path.with_suffix(".json"))
    require(sha(path) == note["sha256"], path)
    legacy = dict(np.load(path))
    f = fold_array(len(ok), split(ev["scene"]))[ids]
    cuts = pd.read_csv(OUT / f"{name}_self_cuts.csv").to_dict("list")
    with np.load(OUT / f"{name}_self.npz") as p:
        alarm = p["self_consensus_flag"]
    start = roles[P["supplementary"][0]].start
    m = PLAN["models"][name]["n_cal"]
    with np.load(OUT / f"{name}_views.npz") as d:
        q = d["views"][m + start :].astype(float)
        mean = d["mean2"][m + start :]
    z = legacy["logits"].astype(float)
    deep = np.mean((legacy["x2"] - mean) ** 2, axis=1)
    output = (zero_mean(z - q.mean(1)) ** 2).sum(1)
    units = lambda k: np.array(cuts[k])[f[start:]]
    top = np.maximum(deep / units("q_view_late"), output / units("q_centered"))
    conflict = (q.argmax(2) != z.argmax(1)[:, None]).all(1) & (q.mean(1).argmax(1) != z.argmax(1))
    old = (conflict + top / (1 + top)) > units("self_consensus")
    rows = []
    for role in P["supplementary"]:
        j = roles[role]
        sub = slice(j.start - start, j.stop - start)
        ref = np.load(SUP.parent / name / f"{role}_scores.npz")["predictions"]
        rows.append(
            report(
                name,
                role,
                z[sub],
                ref,
                info["order"][j, 0],
                ev["label"][ids[j]],
                ok[ids[j]],
                alarm[j],
                old[sub],
                note["batch"],
            )
        )
    return rows


def extra(name, data, device):
    ref, angles, refsc, normal, ev, paths, paired = data
    ck, inp, root = check_config(name, ev, paths, paired)
    batch = yaml.safe_load((root.parent / "config.yaml").read_text("utf8"))["batch_size"]
    net = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    taps = [Point(k, "fixed") for k in RULE["models"][name]["taps"]]
    z, h = capture(net, taps, torch.from_numpy(ref).split(P["batch"]), device)
    bank = load_bank().bank([v.numpy() for v in h], z, angles)
    source = ROOT / "scripts/studies/sar_benchmark/generate_standard_attacks.py"
    require(sha(source) == inp["script_sha256"], "archived inference format")
    clean = dict(np.load(DEST / name / "normal.npz"))
    parts = split(ev["scene"])
    units, cuts = scale_and_calibrate(clean, parts, ev["scene"])
    y = ev["label"]
    ok = clean["pred"] == y
    records = []
    for role in ROLES[1:]:
        x, pack, _ = cached(root, name, role, inp, y, clean["pred"])
        q = dict(np.load(DEST / name / f"{role}.npz"))
        original_flag = predict(q, parts, units, cuts)[1]["self_consensus"]
        # Replay the archive batch and compare the full five model calls, keeping
        # fit and threshold parameters fixed at the primary 16-item implementation.
        images = torch.from_numpy(x)
        net.to(memory_format=torch.contiguous_format)
        by_batch, _ = capture(net, [taps[-1]], images.split(batch), device)
        net.to(memory_format=torch.channels_last)
        by_layout, _ = capture(net, [taps[-1]], images.split(P["batch"]), device)
        z, h = capture(net, [taps[-1]], images.split(batch), device)
        pad = torch.nn.functional.pad(images, (1, 1, 1, 1), mode="reflect")
        out = []
        for dy, dx in P["support"]["translations"]:
            view = pad[:, :, 1 + dy : 129 + dy, 1 + dx : 129 + dx].contiguous()
            v, u = capture(net, [taps[-1]], view.split(batch), device)
            out.append((v, u[0].numpy()))
        z = z.astype(float)
        views = np.stack([v for v, h0 in out], axis=1).astype(float)
        avg = np.stack([h0 for _, h0 in out]).astype(float).mean(0)
        diff = (h[0].numpy().astype(float) - avg) @ bank["proj2"]
        conflict = (views.argmax(2) != z.argmax(1)[:, None]).all(1) & (
            views.mean(1).argmax(1) != z.argmax(1)
        )
        repeated = dict(
            q,
            view_late=(diff**2).mean(1),
            vote_only=conflict.astype(float),
            centered=(zero_mean(z - views.mean(1)) ** 2).sum(1),
        )
        repeated_flag = predict(repeated, parts, units, cuts)[1]["self_consensus"]
        row = report(
            name,
            role,
            z,
            pack["adv_predictions"],
            q["pred"],
            y,
            ok,
            original_flag,
            repeated_flag,
            batch,
        )
        row.update(
            batch_only=(by_batch.argmax(1) != q["pred"]).sum(),
            format_only=(by_layout.argmax(1) != q["pred"]).sum(),
            batch_after_format=(by_layout.argmax(1) != z.argmax(1)).sum(),
            format_after_batch=(by_batch.argmax(1) != z.argmax(1)).sum(),
        )
        records.append(row)
        print(name, role, row["changed"], row["same_changed"], flush=True)
    return records


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api="blas"):
        rows = [r for name in MODELS for r in main_set(name)]
        pd.DataFrame(rows).to_csv(OUT / "batch_five_primary.csv", index=False)
        print("main verified", flush=True)
        images = input_images()
        for name in RULE["models"]:
            new = extra(name, images, "cuda" if torch.cuda.is_available() else "cpu")
            pd.DataFrame(new).to_csv(DEST / name / "batch.csv", index=False)
            rows += new
        pd.DataFrame(rows).to_csv(OUT / "batch_five.csv", index=False)
