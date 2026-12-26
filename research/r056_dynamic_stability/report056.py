"""Run the paper-style experiment and the project's independent normal calibration separately."""

import argparse
import numpy as np
import pandas as pd
from scipy.special import expit

from base056 import P, TAGS, OUT, NET, check, digest, read, write, signed
from capture056 import DSS_FILE, E, I, path, noise_group
from readout056 import (
    PAPER,
    PROJECT,
    READ,
    MAIN,
    NORMS,
    SOURCE,
    current_predictions,
    dataset,
    partition,
    representation,
    paper_result,
    project_result,
    save,
)
from train056 import WEIGHTS


def runs(mode):
    for variant in READ["variants"]:
        yield variant, MAIN, I["loops"], variant
    for step in READ["steps"]:
        if step not in (1, I["loops"]):
            yield "full", MAIN, step, "steps_" + str(step)
    if mode == "signed" and "linf" in READ["norms"]:
        yield "full", "linf", I["loops"], "full_linf"
    for norm in NORMS["compare"]:
        if norm == MAIN:
            continue
        for variant in NORMS["variants"]:
            yield variant, norm, I["loops"], variant + "_" + norm
        for step in NORMS["prefixes"]:
            yield "full", norm, step, "steps_" + str(step) + "_" + norm


def training_sets(tags, mode):
    for source in PROJECT["refit"]:
        if mode != "signed" and source not in ("matched", SOURCE, "pooled"):
            continue
        if source == "matched":
            for t in tags:
                yield "matched", t, [t]
        elif source == "pooled":
            if set(PROJECT["pooled"]) <= set(tags):
                yield "pooled", source, tags
        elif source in tags:
            yield source, source, tags


def serialize(head, cuts, mode, source, context, norm):
    # Decision thresholds are preferable to rounded probabilities for saturated logits.
    payload = dict(
        model=NET,
        dataset=P["manifest"],
        weight=P["weight"],
        repair=digest(WEIGHTS),
        implementation=digest(DSS_FILE),
        readout=signed("readout056.py", "report056.py", "evaluation.yaml", "norms056.yaml"),
        loops=I["loops"],
        rate=P["mask_fraction"],
        norm=norm,
        source=source,
        mode=mode,
        threshold_log_odds=cuts,
        threshold_probability={k: float(expit(v)) for k, v in cuts.items()},
        fit_fold=PROJECT["train"],
        calibration_fold=PROJECT["calibrate"],
        test_fold=PROJECT["test"],
        input_packs=context,
        parameters=head,
    )
    write(OUT / "detectors" / norm / (source + ".json"), payload)


def descriptive(data, tags):
    rows = []
    masks = []
    for t, a in data.items():
        sel = a["fold"] == PROJECT["test"]
        if t in tags:
            sel = sel & a["success"]
        yy = a["label"][sel]
        pred = a["pred"][sel]
        for i in range(I["loops"]):
            h = a["holes"][sel, i]
            c = a["coverage"][sel, i]
            masks.append(
                dict(
                    tag=t,
                    step=i + 1,
                    n=len(pred),
                    holes=h.mean(),
                    max_holes=h.max(),
                    coverage=np.median(c) / 16384,
                    coverage_mean=c.mean() / 16384,
                )
            )
            for j, kind in enumerate(I["inputs"]):
                new = a["logits"][sel, i, j].argmax(-1)
                dx, dz = a["features"][sel, i, :, j, I["norms"].index(MAIN)].T
                rows.append(
                    dict(
                        tag=t,
                        step=i + 1,
                        kind=kind,
                        n=len(pred),
                        correct_before=(pred == yy).sum(),
                        correct=(new == yy).sum(),
                        changed=(new != pred).sum(),
                        pixel_mean=dx.mean(),
                        logit_mean=dz.mean(),
                        pixel_median=np.median(dx),
                        logit_median=np.median(dz),
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(masks)


def benchmark(data, tags, mode, folder, release=True):
    n = data["normal"]
    paper_fold = partition(n)
    paper_data = current_predictions(data, tags)
    context = {t: read(path(mode, t).with_suffix(".json"))["sha256"] for t in data}
    paper_rows, project_rows = [], []
    for variant, norm, num, label in runs(mode):
        v = representation(data, variant, norm, num)
        for training, source, targets in training_sets(tags, mode):
            if training in ("matched", SOURCE):
                for f in range(PAPER["folds"]):
                    rows = paper_result(paper_data, v, targets, source, variant, paper_fold == f)
                    for r in rows:
                        r.update(
                            fold=f, variant=label, training=training, dimension=v["normal"].shape[1]
                        )
                    paper_rows.extend(rows)
            if training not in ("matched", SOURCE) and variant not in (
                *NORMS["variants"],
                "raw_logits",
            ):
                continue
            rows, _, head, cuts = project_result(data, v, targets, source, variant)
            if (
                release
                and variant == "full"
                and num == I["loops"]
                and norm in NORMS["compare"]
                and mode == "signed"
                and training in ("matched", "pooled")
            ):
                serialize(head, cuts, mode, source, context, norm)
            for r in rows:
                r.update(variant=label, training=training, dimension=v["normal"].shape[1])
            project_rows.extend(rows)
    p = pd.DataFrame(paper_rows)
    h = pd.DataFrame(project_rows)
    save(folder + "paper", p)
    save(folder + "project", h)
    index = ["training", "variant", "tag"]
    s = (
        p.groupby(index, sort=False)
        .agg(
            auc=("auc", "mean"),
            auc_sd=("auc", "std"),
            vs_clean=("vs_clean", "mean"),
            vs_noisy=("vs_noisy", "mean"),
            positive=("n", "sum"),
            probability_auc=("auroc_probability", "mean"),
        )
        .reset_index()
    )
    primary = p[p.fold == PAPER["primary_fold"]][index + ["fit", "n", "auc"]].rename(
        columns={"fit": "train_triplets", "n": "test_triplets", "auc": "first_holdout_auc"}
    )
    s = s.merge(primary, on=index, validate="one_to_one")
    save(folder + "paper_summary", s)
    pooled = []
    families = {
        "paper5": PAPER["matched"],
        "transfer4": [t for t in PAPER["matched"] if t != SOURCE],
    }
    if set(TAGS) <= set(tags):
        families.update(project8=TAGS, project6=TAGS[:6])
    for family, conditions in families.items():
        if not set(conditions) <= set(tags):
            continue
        g = h[h.tag.isin(conditions)]
        stats = [
            "auc",
            "tpr",
            "tpr_at_fpr",
            "common_tpr_at_fpr",
            "wrong_auc",
            "normal",
            "matched_auc",
            "noisy",
            *[c for c in ("external", *E["noise"]["additional"]) if c in h],
        ]
        z = g.groupby(["training", "variant", "alpha"], sort=False)
        means = z[stats].mean()
        totals = z[
            ["tp", "n", "always_wrong", "always_wrong_tp", "stable", "stable_tp", "final_correct"]
        ].sum()
        pooled.append(means.join(totals).reset_index().assign(family=family))
    if pooled:
        save(folder + "overall", pd.concat(pooled, ignore_index=True))
    trace, masks = descriptive(data, tags)
    save(folder + "trajectories", trace)
    save(folder + "masks", masks)
    save(
        folder + "scenes",
        pd.DataFrame(
            dict(
                id=n["ids"],
                scene=n["scene"],
                label=n["label"],
                paper_fold=paper_fold,
                project_fold=n["fold"],
            )
        ),
    )
    print(mode, "paper holdout and mean of scene folds")
    print(
        s[(s.variant == "full") & s.training.isin(["matched", SOURCE])]
        .round(4)
        .to_string(index=False)
    )
    print("5% normal calibration")
    cols = ["training", "tag", "n", "tp", "tpr", "auc", "tpr_at_fpr", "fp", "wrong_fp", "noisy"]
    if "external" in h:
        cols.append("external")
    print(
        h[(h.alpha == 0.05) & (h.variant == "full") & h.training.isin(["matched", SOURCE])][cols]
        .round(4)
        .to_string(index=False)
    )
    return p, h


def run(mode, available=False):
    tags = TAGS if mode == "signed" else PAPER["matched"]
    controls = ["external", *list(E["noise"]["additional"])] if mode == "signed" else ["external"]
    if available:

        def done(t):
            return path(mode, t).with_suffix(".json").exists()

        tags = [t for t in tags if done(t) and done(noise_group(t))]
        controls = [t for t in controls if done(t)]
    check(SOURCE in tags, "waiting for FGSM and its matched noise")
    data = dataset(mode, tags, controls)
    return benchmark(
        data, tags, mode, ("partial_" if available else "") + mode + "/", release=not available
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="+", choices=["signed", "random", "fixed", "joint"])
    parser.add_argument(
        "--available", action="store_true", help="write clearly separated interim tables only"
    )
    args = parser.parse_args()
    for mode in args.mode:
        run(mode, args.available)
