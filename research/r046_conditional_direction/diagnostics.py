"""Descriptive checks of conditional variance, calibration transport and paired decisions."""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from capture import scores_for
from intervals046 import draws
from metrics046 import score, thresholds, table, mean
from scoring import S
from study import P, OUT, MODELS, TAGS, read, require


def paired_effects(name, normal):
    methods = ["proj", "gap_change", "phase_standard", "pixel", "low_margin"]
    result = []
    cuts = {k: thresholds(normal, k) for k in methods + ["standard"]}
    for role in ["normal", "external", *TAGS]:
        x = scores_for(name, role)
        masks = [(role, x["success"] if role in TAGS else np.ones(len(x["ids"]), bool))]
        if role == "normal":
            masks.append(("normal_wrong", normal["label"] != normal["pred"]))
        a = score(x, "standard") > cuts["standard"][x["fold"]]
        for method in methods:
            b = score(x, method) > cuts[method][x["fold"]]
            for key, mask in masks:
                result.append(dict(model=name, role=key, reference=method, n=mask.sum(),
                                   standard_only=(mask & a & ~b).sum(), reference_only=(mask & b & ~a).sum(),
                                   both=(a & b & mask).sum(), neither=(~a & ~b & mask).sum(),
                                   diff=mean(a[mask])-mean(b[mask])))
    return result


def scores_statistics(name, role, a, level):
    sel = a["success"] if role in TAGS else np.ones(len(a["ids"]), bool)
    share = a["slope"][sel].astype(float)
    z = a["standard"][sel].astype(float)
    raw = a["proj"][sel].astype(float)
    y = a["signed"][sel].astype(float)
    noise = a["injected"][sel].astype(float)
    reduction = a["correction"][sel].astype(float)
    require(np.allclose(y**2, raw, atol=1e-11, rtol=2e-6), "numerator")
    require(np.allclose(y, reduction-noise, atol=2e-6), "injected noise")
    mean_sq = raw.mean()
    # Correction and injected noise are correlated. Do not treat them as orthogonal components.
    g = a["scene"][sel]
    _, scene = np.unique(g, return_inverse=True)
    samples = draws(g)
    by_scene = np.bincount(scene, z.mean(1))
    sim = (samples @ by_scene) / (samples @ np.bincount(scene).astype(float))
    lc, hc = np.quantile(sim, [.025, .975])
    return dict(model=name, tag=role, n=len(y), score_mean=z.mean(), score_low=lc, score_high=hc,
                score_median=np.median(z.mean(1)), score_p95=np.quantile(z.mean(1), .95),
                sd_directional=np.sqrt(mean_sq), predicted_rms=level / 255 * np.sqrt(share.mean()),
                injected_rms=np.sqrt(np.mean(noise**2)), correction_rms=np.sqrt(np.mean(reduction**2)),
                signed_direction_mean=y.mean(), slope_mean=share.mean(), slope_cv=share.std()/share.mean(),
                slope_p05=np.quantile(share,.05), slope_p95=np.quantile(share,.95),
                rank_agreement=spearmanr(raw.mean(1), z.mean(1)).statistic,
                pair_kept=a["same_pair"][sel].mean(), top_kept=a["same_top"][sel].mean(),
                disjoint=a["disjoint"][sel].mean(), pixel_rms=np.sqrt(a["pixel"][sel].mean()),
                gap_change_mean=a["gap_change"][sel].mean(), grad_mean=a["grad"][sel].mean(),
                mean_tail=z[z >= np.quantile(z,.99)].sum()/z.sum())


def normal_effects(name, normal):
    groups = []
    other = scores_for(name, "external")
    for key in ["standard", "proj", "gap_change", "phase_standard", "pixel"]:
        cut = thresholds(normal, key)
        for tag, x in (("normal", normal), ("external", other)):
            hits = score(x, key) > cut[x["fold"]]
            for idx in np.unique(x["label"]):
                subset = x["label"] == idx
                good = subset & (x["pred"] == x["label"])
                groups.append(dict(model=name, method=key, role=tag, label=idx, n=subset.sum(),
                                   alarms=hits[subset].sum(), fpr=mean(hits[subset]), correct=good.sum(),
                                   correct_alarms=hits[good].sum(), fpr_correct=mean(hits[good])))
    return groups


def run(names):
    level = read(OUT / "selection.json")["chosen"]
    rows, paired, natural = [], [], []
    for name in names:
        normal = scores_for(name, "normal")
        for role in ["normal", "external", *TAGS]:
            rows.append(scores_statistics(name, role, scores_for(name, role), level))
        paired.extend(paired_effects(name, normal))
        natural.extend(normal_effects(name, normal))
    target = OUT / "interim" if names != MODELS else OUT
    target.mkdir(exist_ok=True, parents=True)
    table("paired_alarms", paired, target)
    table("normal_by_class", natural, target)
    data = table("score_diagnostics", rows, target)
    print(data[data.tag.isin(["normal", "external"])][
        ["model", "tag", "score_mean", "score_low", "score_high", "slope_cv",
         "rank_agreement", "pair_kept"]].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    run(parser.parse_args().models)
