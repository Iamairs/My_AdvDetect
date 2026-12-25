"""Paired pilot only. All shares below require the original image."""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from study import (DEV, OUT, P, TAGS, Pace, cached, classifier, clean, labels, require,
                   signatures, store_pack, subset)
from directions import direction, dot, unit, shuffled, random_phase, same_pair

Q = P["probe"]


def perturbation_control(a, change, kind, rng):
    sigma = change.square().mean((1, 2, 3), keepdim=True).sqrt()
    if kind == "quantize":
        # Choose a feasible bit depth approximation from RMS, then remeasure after rounding.
        levels = (1 / (12 ** 0.5 * sigma.clamp_min(1e-8))).round().clamp(1, 255)
        return (a * levels).round() / levels
    if kind == "phase":
        diff = random_phase(change, rng)
    elif kind == "gain":
        diff = a
    else:
        diff = torch.randn(a.shape, generator=rng, device=a.device)
        if kind == "speckle":
            diff = diff * a
    for _ in range(Q["fit_steps"]):
        rms = diff.square().mean((1, 2, 3), keepdim=True).sqrt()
        diff = (a + diff * (sigma / rms.clamp_min(1e-12))).clamp(0, 1) - a
    return (a + diff).clamp(0, 1)


def measure(a, x, net, other, u, pair, negatives, rng):
    delta = x - a
    v, size = unit(delta)
    f = torch.fft.fftfreq(a.shape[-1], device=a.device)
    high = f[:, None].square() + f[None].square() >= Q["high_freq"] ** 2
    fraction = (torch.fft.fft2(v, norm="ortho").abs().square() * high).sum((1, 2, 3))
    smoothed = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    d = x.lerp(smoothed, Q["smooth_weight"])
    t, _, dp, _ = direction(net, d)
    controls = {"oracle": u, "visible": t, "visible_phase": random_phase(t, rng),
                "visible_perm": shuffled(t, rng), **negatives}
    if other is not None:
        controls["visible_other"] = direction(other, d)[0]
    return dict(rms=size / (a.shape[-1] * a.shape[-2]) ** 0.5, high=fraction,
                same_pair=same_pair(dp, pair), pred=net(x).argmax(1),
                **{k: dot(v, g).square() for k, g in controls.items()})


def compare(net, other, a, b, seed):
    u, _, pair, _ = direction(net, a)
    rng = torch.Generator(device=DEV).manual_seed(seed)
    negatives = {"oracle_phase": random_phase(u, rng), "oracle_perm": shuffled(u, rng)}
    if other is not None:
        negatives["oracle_other"] = direction(other, a)[0]
    parts = {}
    for key in ["cache", *Q["controls"]]:
        v = b if key == "cache" else perturbation_control(a, b - a, key, rng)
        null = torch.Generator(device=DEV).manual_seed(seed + 1)
        r = measure(a, v, net, other, u, pair, negatives, null)
        parts.update({key + "_" + k: val for k, val in r.items()})
    return parts


def report(name, role, data):
    rows = []
    correct = data["clean_ok"]
    success = data["success"]
    retained = data["cache_same_pair"]
    missed = correct & (data["cache_pred"] == data["label"])
    for kind in Q["controls"]:
        def pair(col):
            return data["cache_" + col], data[kind + "_" + col]
        x, y = pair("rms")
        match = (np.minimum(x, y) > 0) & (np.maximum(x, y) <= Q["rms_ratio"] * np.minimum(x, y))
        h, g = pair("high")
        band = abs(h - g) <= Q["high_gap"]
        wrong = data[kind + "_pred"] != data["label"]
        for group, allowed in dict(success=success, all=np.ones(len(x), bool),
                                   failed=missed, both_wrong=success & wrong,
                                   stable=success & retained, changed=success & ~retained).items():
            for rule, extra in (("rms", True), ("rms_band", band)):
                m = match & allowed & extra
                row = dict(model=name, tag=role, control=kind, group=group, rule=rule,
                           denominator=int(allowed.sum()), matched=int(m.sum()),
                           pair_kept=int((retained & m).sum()), ordinary_wrong=int((wrong & m).sum()))
                for k in data:
                    if k.startswith(("cache_oracle", "cache_visible")):
                        method = k[6:]
                        t, c = pair(method)
                        row[method] = int((t[m] > c[m]).sum())
                        if m.any():
                            row[method + "_share"] = np.median(t[m])
                            row[method + "_control"] = np.median(c[m])
                rows.append(row)
    return rows


def run():
    torch.set_num_threads(2)
    normal = clean("normal")
    pace = Pace()
    out = OUT / "probe"
    source = signatures("directions.py", "probe.py")
    reports = []
    for name in P["primary"]:
        net = classifier(name)
        other = classifier(P["score"]["counter_backbone"][name])
        base = subset(name, "normal")
        for tag in TAGS:
            begin = time.monotonic()
            ctx = subset(name, tag)
            sel = np.flatnonzero(ctx["fold"] == Q["fold"])
            ids = ctx["ids"][sel]
            arr = cached(name, tag, normal)
            chunks = []
            for i in range(0, len(sel), P["batch"]):
                pace()
                s = slice(i, i + P["batch"])
                a = torch.from_numpy(normal[ids[s]]).to(DEV)
                b = torch.from_numpy(arr[sel[s]]).to(DEV)
                chunks.append(compare(net, other if tag in Q["cross_roles"] else None,
                                      a, b, Q["seed"] + i))
            data = {k: torch.cat([d[k] for d in chunks]).cpu().numpy() for k in chunks[0]}
            data.update(ids=ids, label=labels("normal")[ids], success=ctx["success"][sel],
                        clean_ok=base["pred"][ids] == base["label"][ids])
            n_diff = int((data["cache_pred"] != ctx["pred"][sel]).sum())
            # Rebatching can move CW/DeepFool across a tie. Historical success stays frozen.
            data["cache_pred"] = ctx["pred"][sel]
            require(all(np.isfinite(x).all() for x in data.values()), tag)
            store_pack(out / name / (tag + ".npz"), data,
                       dict(model=name, role=tag, source=source, batch_disagreement=n_diff))
            rows = report(name, tag, data)
            reports.extend(rows)
            frame = pd.DataFrame(reports)
            frame.to_csv(out / "paired.csv", index=False, encoding="utf-8")
            main = next(r for r in rows if r["control"] == "phase" and r["group"] == "success"
                        and r["rule"] == "rms")
            print(name, tag, "s/m/oracle/visible/null", *[main[k] for k in
                ("denominator", "matched", "oracle", "visible", "visible_phase")],
                round(time.monotonic()-begin, 1), "s", pace.maximum, "C", flush=True)
        del net, other


if __name__ == "__main__":
    run()
