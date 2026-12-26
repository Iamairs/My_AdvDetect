"""Check actual GPU calls against stored batches and the documented mask/composition rule."""

import math
import time
import numpy as np
import pandas as pd
import torch

from advdetect.detectors.baselines.dss import observe
from base056 import (
    DEV,
    NET,
    OUT,
    ROOT,
    HERE,
    P,
    R,
    check,
    config,
    digest,
    hash_array,
    paced,
    read,
    reader,
    write,
)
from capture056 import I, ORDER, get, inputs, path
from infer056 import load, read_image
from readout056 import NORMS, PROJECT, REPORT, save

CFG = config("followup.yaml")["analysis"]
NORM = NORMS["combined"]
ALPHA = PROJECT["fpr"][0]


def compare_hooks(monitor, inp):
    calls, gradients, masks = [], [], []

    def log_input(net, args):
        x = args[0]
        calls.append(x.detach().cpu().numpy())
        if x.requires_grad:
            x.register_hook(lambda g: gradients.append(g.detach().cpu().numpy()))

    def log_repair(model, args):
        masks.append([t.detach().cpu().numpy() for t in args])

    first = monitor.net.register_forward_pre_hook(log_input)
    second = monitor.repair.register_forward_pre_hook(log_repair)
    try:
        out = observe(monitor.net, monitor.repair, inp, loops=I["loops"], rate=P["mask_fraction"])
    finally:
        first.remove()
        second.remove()
    check(
        len(calls) == 1 + 2 * I["loops"] and len(gradients) == len(masks) == I["loops"],
        "forward counts",
    )
    k = math.ceil(inp[0].numel() * P["mask_fraction"])
    error = 0.0
    for j, (masked, m) in enumerate(masks):
        prev = calls[0 if j == 0 else j * 2 - 1]
        composed, full = calls[1 + 2 * j : 3 + 2 * j]
        tau = np.sort(gradients[j].reshape(len(inp), -1), axis=1)[:, k - 1]
        np.testing.assert_array_equal(m, gradients[j] > tau[:, None, None, None])
        np.testing.assert_array_equal(masked, m * prev)
        np.testing.assert_array_equal(composed, np.where(m == 1, prev, full))
        for i, y in enumerate([composed, full]):
            z = np.abs(y.astype(float) - calls[0]).reshape(len(y), -1)
            ref = np.stack([np.linalg.norm(z, axis=1), z.sum(1), z.max(1)], 1)
            stored = out["features"][:, j, 0, i].cpu().numpy()
            np.testing.assert_allclose(stored, ref, rtol=3e-5, atol=1e-6)
            error = max(error, float(np.max(abs(ref - stored))))
    return dict(
        input_count=len(inp),
        classifier_calls=len(calls),
        backprop_calls=len(gradients),
        repair_calls=len(masks),
        max_pixel_distance_abs_error=error,
    )


def fixed_replay(monitor, normal, pace):
    saved = get("fixed", "normal")
    n = CFG["fixed_check_n"]
    for start in range(0, n, R["batch"]):
        sl = slice(start, min(start + R["batch"], n))
        with paced(pace):
            imgs = torch.from_numpy(normal[sl]).to(DEV)
            b = observe(
                monitor.net,
                monitor.repair,
                imgs,
                loops=I["loops"],
                rate=P["mask_fraction"],
                mask_rule="fixed",
            )
            for k, out in b.items():
                np.testing.assert_allclose(out.cpu().numpy(), saved[k][sl], rtol=1e-6, atol=2e-6)
    return n


def elapsed(monitor, x, pace):
    """Wall time between synchronizations, after warming up. No disk access or thermal wait."""
    cfg = CFG["timing"]
    rows = []
    for n in (1, cfg["batch"]):
        images = torch.from_numpy(x[:n]).to(DEV)
        for loops in [0, 1, 2, I["loops"]]:
            ms = []
            for i in range(cfg["warmup"] + cfg["repeats"]):
                with paced(pace):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    if loops == I["loops"]:
                        monitor.decision(images)
                    elif loops:
                        observe(
                            monitor.net,
                            monitor.repair,
                            images,
                            loops=loops,
                            rate=P["mask_fraction"],
                        )
                    else:
                        monitor.net(images)
                    torch.cuda.synchronize()
                    if i >= cfg["warmup"]:
                        ms.append(1000 * (time.perf_counter() - begin))
            rows.append(
                dict(
                    loops=loops,
                    batch=n,
                    ms=np.median(ms),
                    per_image_ms=np.median(ms) / n,
                    low_ms=min(ms),
                    high_ms=max(ms),
                    reps=len(ms),
                )
            )
    save("audit/timing", pd.DataFrame(rows))
    return rows


def saved_scores(a, det):
    h = det["parameters"]
    x = np.hstack(
        [
            a["features"][..., I["norms"].index(key)].reshape(len(a["ids"]), -1)
            for key in NORMS["order"]
        ]
    )
    return (x - h["mean"]) / h["scale"] @ h["coefficient"] + h["intercept"]


def individual(d, monitor, original, cut, pace):
    detector = read(OUT / "detectors" / NORM / "pooled.json")
    rng = np.random.default_rng(CFG["sample_seed"])
    rows = []
    for tag in ORDER:
        a = get("signed", tag)
        x, _, _ = inputs(d, original, tag)
        check(
            hash_array(x) == read(path("signed", tag).with_suffix(".json"))["pixels"],
            "input change",
        )
        saved = saved_scores(a, detector)
        mask = a["fold"] == PROJECT["test"]
        if a["success"].any():
            mask &= a["success"]
        idx = rng.choice(np.flatnonzero(mask), size=CFG["audit_samples_per_tag"], replace=False)
        for i in idx:
            with paced(pace):
                image = torch.from_numpy(np.array(x[i : i + 1], copy=True)).to(DEV)
                z = monitor.net(image)
                label = int(z.argmax(1).item())
                score = monitor.decision(image).item()
                check(np.isfinite(score), "decision")
            rows.append(
                dict(
                    tag=tag,
                    id=a["ids"][i],
                    old_pred=a["pred"][i],
                    single_pred=label,
                    old_score=saved[i],
                    single_score=score,
                    old_alarm=saved[i] > cut,
                    single_alarm=score > cut,
                )
            )
        print(
            tag,
            "singleton replay",
            len(idx),
            "alarms changed",
            sum(row["old_alarm"] != row["single_alarm"] for row in rows if row["tag"] == tag),
            flush=True,
        )
        del x
    df = pd.DataFrame(rows)
    save("audit/single_image", df)
    return dict(
        n=len(df),
        different_prediction=int((df.old_pred != df.single_pred).sum()),
        different_alarm=int((df.old_alarm != df.single_alarm).sum()),
        median_score_difference=float(abs(df.old_score - df.single_score).median()),
    )


def run():
    d = reader()
    pace = d.Pace()
    normal = d.clean("normal")
    a = get("signed", "normal")
    i = int(np.flatnonzero(a["fold"] == PROJECT["test"])[0])
    png = d.DATA / d.records()["normal"][i]["output"]
    np.testing.assert_array_equal(read_image(png).numpy(), normal[i : i + 1])
    rec = dict(
        model=NET,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        example=str(png.relative_to(ROOT).as_posix()),
        source=digest(HERE / "replay056.py"),
    )
    for norm in NORMS["compare"]:
        monitor, cut = load("pooled", ALPHA, DEV, norm)
        cfg = read(OUT / "detectors" / norm / "pooled.json")
        x = torch.from_numpy(normal[: R["batch"]]).to(DEV)
        with paced(pace):
            z = monitor.decision(x)
            v = monitor.score(x)
        features = a["features"][: len(x)]
        feats = np.hstack(
            [
                features[..., I["norms"].index(name)].reshape(len(x), -1)
                for name in (NORMS["order"] if norm == NORM else [norm])
            ]
        )
        h = cfg["parameters"]
        expected = (feats - h["mean"]) / h["scale"] @ h["coefficient"] + h["intercept"]
        np.testing.assert_allclose(z.cpu().numpy(), expected, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(torch.sigmoid(z), v)
        rec[norm] = dict(cut=cut, max_score_error=float(abs(z.cpu().numpy() - expected).max()))
    check(norm == NORM, "monitor order")
    with paced(pace):
        rec["hooks"] = compare_hooks(monitor, x)
    rec["fixed_replay"] = fixed_replay(monitor, normal, pace)
    rec["latency"] = elapsed(monitor, normal, pace)
    print("timing and masks", rec, flush=True)
    rec["individual"] = individual(d, monitor, normal, cut, pace)
    rec["peak_C"] = pace.maximum
    write(REPORT / "audit/replay.json", rec)
    print("single images", rec["individual"], flush=True)


if __name__ == "__main__":
    run()
