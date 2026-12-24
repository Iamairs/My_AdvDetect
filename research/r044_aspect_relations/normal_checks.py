"""Evaluate the frozen rules on ordinary transformations of normal MSTAR chips only."""

import argparse
import time
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from settings import (
    CENTERS,
    DEST,
    HERE,
    LEVELS,
    MODELS,
    OPT,
    OUT,
    PLAN,
    PRIOR,
    require,
    sha,
    read_json,
    json_write,
    bound_pack,
)
from common import verified
from reports_io import read, save, joined, percentage, paired, check_run
from stress_inputs import T, transform

FILE = HERE / "normal_checks.yaml"
CFG = yaml.safe_load(FILE.read_text("utf8"))
METHODS = CFG["methods"]


def capture_normal(name, normal, device):
    import torch
    from prepare import capture
    from extract import load_net, translate

    net, taps, _, _ = load_net(name, device)
    folder = DEST / name / "normal"
    folder.mkdir(exist_ok=True)
    identity = {
        str(p.name): sha(p)
        for p in (
            FILE,
            HERE / "normal_checks.py",
            HERE / "extract.py",
            HERE / "protocol.yaml",
            PRIOR / "prepare.py",
            PRIOR / "stress_inputs.py",
            PRIOR / "response.yaml",
        )
    }
    for tag in CFG["conditions"]:
        start = time.monotonic()
        seed = T["rng"] + T["conditions"].index(tag)
        prior = OUT / "controls" / name / (tag + ".npz")
        z = bound_pack(prior)
        a = transform(normal, tag, seed)
        require(
            len(a) == OPT["normal_n"] and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1,
            tag,
        )
        require(np.array_equal(z["ids"], np.arange(len(a))), tag)
        packet = []
        for x in torch.from_numpy(a).split(OPT["chunk"]):
            layers = []
            for dy, dx in CENTERS:
                logits, features = capture(
                    net, taps, translate(x, dy, dx).split(OPT["batch"]), device
                )
                layers.append([v.numpy() for v in features] + [logits])
            batch = {}
            for level, v in zip(LEVELS, zip(*layers), strict=True):
                batch[level] = v[0]
                data = np.stack(v, 1).astype(float)
                if level == "logits":
                    data -= data.mean(2, keepdims=True)
                steps = data[:, :1] - data[:, 1:]
                batch["curvature_" + level] = np.square(steps.mean(1)).mean(1)
                if level == "late":
                    batch["first_late"] = np.square(steps).mean((1, 2))
            packet.append(batch)
        data = {k: np.concatenate([b[k] for b in packet]) for k in packet[0]}
        require(np.array_equal(data["logits"].argmax(1), z["pred"]), (tag, "prediction"))
        np.testing.assert_allclose(
            data["curvature_logits"] * data["logits"].shape[1], z["centered"], rtol=1e-6, atol=1e-8
        )
        out = folder / (tag + ".npz")
        np.savez(out, **data)
        json_write(
            out.with_suffix(".json"),
            dict(
                model=name,
                checkpoint=PLAN["models"][name]["checkpoint"],
                condition=tag,
                sha256=sha(out),
                source=sha(prior),
                seed=seed,
                code=identity,
            ),
        )
        print(name, tag, len(a), round(time.monotonic() - start, 1), flush=True)


def evaluate_normal(name):
    import curves
    import relations
    from run_scores import five_raw

    check_run(name)
    src, bank, ev, keep, _ = verified(name)
    c = read(name, "context")
    idx = np.flatnonzero(c["role"] == "normal")
    n = len(idx)
    require(np.array_equal(idx, np.arange(n)), "normal indices")
    fold = c["fold"][idx]
    par = read(name, "parameters")
    line = pd.read_csv(DEST / name / "calibration.csv", float_precision="round_trip").set_index(
        ["method", "fold"]
    )
    units = pd.read_csv(OUT / f"{name}_self_cuts.csv", float_precision="round_trip")
    before = read(name, "flags", METHODS)
    rows = []
    for tag in CFG["captured"] + CFG["conditions"]:
        if tag in CFG["captured"]:
            normal = tag == "normal"
            val = read(name, "scores" if normal else "shift_scores", METHODS)
            pred = c["pred"][:n] if normal else read(name, "shift_context", ["pred"])["pred"][:n]
            values = {k: v[:n] for k, v in val.items()}
        else:
            path = DEST / name / "normal" / (tag + ".npz")
            meta = read_json(path.with_suffix(".json"))
            require(
                meta["code"]["normal_checks.py"] == sha(HERE / "normal_checks.py")
                and meta["code"]["normal_checks.yaml"] == sha(FILE),
                "normal check code",
            )
            data = bound_pack(path)
            prior = OUT / "controls" / name / (tag + ".npz")
            require(
                meta["source"] == sha(prior)
                and meta["checkpoint"] == PLAN["models"][name]["checkpoint"],
                tag,
            )
            z = bound_pack(prior)
            order = np.argsort(-data["logits"], kind="stable")[:, :2]
            pred = order[:, 0]
            raw = [data[k] for k in LEVELS[:3]]
            proj = [(v - bank[f"mean{j}"]) @ bank[f"proj{j}"] for j, v in enumerate(raw)]
            ref = [src[f"train{j}"][keep] for j in range(3)]
            projected = [bank[f"lib{j}"] for j in range(3)]
            rel, fits, _ = relations.scores(
                proj, raw, projected, ref, bank["az"], bank["groups"], ev["az"], pred, simple=True
            )
            curve, _ = curves.scores(
                raw, ref, bank["az"], bank["groups"], order, ev["az"], simple=True
            )
            v = {k: data[k] for k in ["first_late", *["curvature_" + k for k in LEVELS]]}
            v["relative_late"] = v["curvature_late"] / np.maximum(
                v["first_late"], OPT["curvature"]["floor"]
            )
            vote = ((z["flip"] == 1) & (z["overlap"] > 0)).astype(float)
            peak = np.maximum(
                z["view_late"] / units.q_view_late.to_numpy()[fold],
                z["centered"] / units.q_centered.to_numpy()[fold],
            )
            values = {
                **rel,
                **curve,
                **v,
                "original": z["original"],
                "self_consensus": vote + peak / (1 + peak),
                "rel_ridge": np.empty(n),
                "raw": np.empty(n),
            }
            for f in range(3):
                q = fold == f
                coef = par[f"fold{f}_rel_ridge_coef"]
                predicted = fits.shallow[q] @ coef.T + par[f"fold{f}_rel_ridge_intercept"]
                values["rel_ridge"][q] = np.square(fits.deep[q] - predicted).mean(1)
                values["raw"][q] = five_raw(dict(**v, vote=vote), scale=par[f"scale{f}"])[q]
            require(set(values) == set(METHODS), tag)
            np.savez(DEST / name / "normal" / ("scores_" + tag + ".npz"), **values)
        ok = pred == ev["label"]
        for key, z in values.items():
            cut = line.loc[key, "threshold"].sort_index().to_numpy()[fold]
            require(np.isfinite(z).all(), key)
            alarm = z > cut
            rows.append(
                dict(
                    model=name,
                    condition=tag,
                    method=key,
                    correct=int(ok.sum()),
                    correct_fp=alarm[ok].sum(),
                    fpr_correct=percentage(alarm[ok]),
                    **paired(before[key][idx], alarm),
                )
            )
    save(rows, "normal_checks", model=name)
    print(name, len(rows), "normal-only rows", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    models = args.models or MODELS
    require(set(models) <= set(MODELS), "models")
    if args.capture:
        import sys
        import torch

        # The r040 source directory also contains extract.py.
        sys.path.insert(0, str(HERE))
        from extract import read_images

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)
        with torch.inference_mode():
            normal = read_images()[-1]
            for name in models:
                capture_normal(name, normal, device)
    else:
        for name in models:
            evaluate_normal(name)
        if all((DEST / k / "normal_checks.csv").exists() for k in MODELS):
            all_rows = save(joined("normal_checks"), "normal_checks")
            print(
                all_rows.groupby(["method", "condition"])
                .after_rate.mean()
                .unstack()
                .round(2)
                .to_string()
            )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
