"""Choose a single level from normal development scenes. Validate using untouched scenes."""

import argparse
import numpy as np
import pandas as pd
from capture import source, scores_for
from scoring import S
from study import MODELS, P, OUT, digest, read, read_pack, require, signatures, write
from denoise import model_path


def variance_table(a, level, prefix="", reference=None):
    """One row per draw for calibration bins. One loss per chip for scene inference."""
    scale = (level / 255) ** 2
    val = a[prefix + "proj"].astype(float) / scale
    raw = a[prefix + "slope"].astype(float)
    slope = raw.clip(min=S["slope_floor"])
    grad = a[prefix + "grad"]
    z = val / slope
    require(np.allclose(z, a[prefix + "standard"], rtol=2e-6), "wrong standardization")
    # For a fixed mean function, log(v) + residual^2/v targets the conditional second
    # moment even for non-Gaussian data. The scalar oracle here is descriptive only.
    ideal = val.mean()
    c = reference["constant"] if reference else ideal
    gain = reference["scale_factor"] if reference else z.mean()
    loss_const = np.log(c) + val / c
    loss_raw = np.log(slope) + z
    loss_rescaled = np.log(gain * slope) + z / gain
    bins = []
    for j, ix in enumerate(np.array_split(np.argsort(raw.ravel(), kind="stable"), S["bins"])):
        actual, expected = val.ravel()[ix], slope.ravel()[ix]
        bins.append(dict(bin=j + 1, n=len(ix), empirical=actual.mean(), expected=expected.mean(),
                         ratio=actual.mean()/expected.mean(), mean_score=(actual/expected).mean()))
    r = dict(n=len(a["ids"]), draws=val.size, constant=ideal, scale_factor=z.mean(),
             sd=float(z.std()), negative=int((raw < 0).sum()), clamped=int((raw <= S["slope_floor"]).sum()),
             zero_grad=int((grad <= S["grad_floor"]).sum()),
             bad=((raw <= S["slope_floor"]) | (grad <= S["grad_floor"])).mean(),
             slope01=np.quantile(raw, .01), slope50=np.median(raw), slope99=np.quantile(raw, .99),
             slope_cv=raw.std() / raw.mean(), residual_mean=(a["signed"].mean() * 255 if not prefix else np.nan),
             constant_used=c, scale_used=gain, loss_raw=loss_raw.mean(), loss_const=loss_const.mean(),
             loss_scaled=loss_rescaled.mean(), gain_raw=(loss_const - loss_raw).mean(),
             gain_scaled=(loss_const - loss_rescaled).mean(),
             oracle_gain=(np.log(ideal) + 1 - loss_raw.mean()),
             binned_mae=np.mean([abs(b["empirical"] - b["expected"]) for b in bins]))
    delta = np.vstack([(loss_const - loss_raw).mean(1), (loss_const - loss_rescaled).mean(1)])
    return r, bins, delta


def stability(a):
    ok = a["pred"] == a["label"]
    same = a["same_top"]
    return dict(correct=int(ok.sum()), accuracy=ok.mean(), same_top=same.mean(),
                flip_correct=(~same[ok]).mean(), same_pair=a["same_pair"].mean(),
                disjoint=a["disjoint"].mean(), pixel_ratio=a["pixel"].mean(),
                noise_only=np.mean(a["injected"].astype(float)**2),
                correction=np.mean(a["correction"].astype(float)**2),
                score_repeat_sd=a["standard"].std(1).mean())


def eligible(r):
    low, high = S["mean_range"]
    return bool(r["bad"] <= S["max_bad"] and low <= r["scale_factor"] <= high
                and r["same_pair"] >= S["min_pair_agreement"]
                and r["flip_correct"] <= S["max_flip_correct"])


def development():
    rows, groups, inputs = [], [], {}
    for name in P["primary"]:
        for level in P["train"]["sigmas_255"]:
            path = OUT / "development" / name / f"sigma_{level}.npz"
            a = read_pack(path, dict(source=source(), model=digest(model_path(level)), level=level,
                                     tag="dev", name=name, seed=S["dev_seed"], repeats=S["dev_repeats"]))
            inputs[str(path.relative_to(OUT))] = digest(path)
            r, bins, _ = variance_table(a, level)
            rec = dict(name=name, level=level, **r, **stability(a))
            rec["eligible"] = eligible(rec)
            rows.append(rec)
            groups.extend(dict(name=name, level=level, **b) for b in bins)
    valid = [k for k in P["train"]["sigmas_255"] if all(r["eligible"] for r in rows if r["level"] == k)]
    choice = max(valid) if valid else S["fallback_255"]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "development.csv", index=False, encoding="utf-8")
    pd.DataFrame(groups).to_csv(OUT / "development_bins.csv", index=False, encoding="utf-8")
    write(OUT / "selection.json", dict(chosen=choice, eligible=valid, fallback=not valid, capture=source(),
          source=signatures("variance.py"), inputs=inputs, table=digest(OUT / "development.csv")))
    print(frame[["name", "level", "scale_factor", "slope_cv", "gain_raw", "gain_scaled",
                 "flip_correct", "same_pair", "eligible"]].to_string(index=False))
    print("selected sigma/255", choice, "fallback", not valid)


def scene_ci(scene, deltas):
    _, j = np.unique(scene, return_inverse=True)
    n = j.max() + 1
    rng = np.random.default_rng(S["bootstrap_seed"])
    counts = rng.multinomial(n, np.full(n, 1/n), S["bootstrap_draws"])
    sums = np.stack([np.bincount(j, x) for x in deltas])
    value = sums @ counts.T / (counts @ np.bincount(j))[None, :]
    return np.quantile(value, [.025, .975], axis=1)


def validate(names):
    level = read(OUT / "selection.json")["chosen"]
    rows, groups = [], []
    for name in names:
        # Independent 17° cal17 is only a source for the diagnostic constant/scale,
        # never a source of thresholds for the main 15° protocol.
        ref = scores_for(name, "cal17")
        for role in ("cal17", "normal", "external"):
            a = scores_for(name, role)
            for prefix in ("", "phase_", "other_"):
                baseline = variance_table(ref, level, prefix)[0]
                r, bins, delta = variance_table(a, level, prefix, baseline)
                ci = scene_ci(a["scene"], delta)
                keys = dict(model=name, role=role, direction=prefix.rstrip("_") or "decision")
                rows.append(dict(**keys, level=level, **r, **stability(a), raw_low=ci[0, 0], raw_high=ci[1, 0],
                                 scaled_low=ci[0, 1], scaled_high=ci[1, 1]))
                groups.extend(dict(**keys, **b) for b in bins)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "variance.csv", index=False, encoding="utf-8")
    pd.DataFrame(groups).to_csv(OUT / "variance_bins.csv", index=False, encoding="utf-8")
    print(table.query("role == 'normal' and direction == 'decision'")[
        ["model", "scale_factor", "slope_cv", "gain_raw", "raw_low", "raw_high", "gain_scaled",
         "flip_correct", "same_pair", "bad"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["select", "validate"])
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = parser.parse_args()
    if args.part == "select":
        development()
    else:
        validate(args.models)
