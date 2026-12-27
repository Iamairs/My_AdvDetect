"""Evaluate locked scores, preserving cached identities, denominators and single-image diagnostics."""
import numpy as np
import pandas as pd

from data058 import (
    KEYS, P, S, OUT, TAGS, INFO, check, source, load, design, subset, signature, write, digest, read,
)
from views058 import V, augment, location
from metrics058 import frames, preview, table
from model058 import Models, EVAL, FILE, NAME, frozen_score, learned
import score057 as old

CHECKS = EVAL["checks"]
PRIOR = dict(dss="dss", spatial="error", resnet_ridge="ridge", replace="replace")
OBS = OUT/"scores"
REPORT = OUT/"report"
VERSION = ("report058.py", "metrics058.py", "model058.py", "evaluation.yaml", "views058.py",
           "views.yaml", "screen058.py", "screen.yaml", "conditional058.py", "conditional.yaml",
           "mask058.py", "mask.yaml", "contrast058.py", "contrast.yaml", "predict058.py", "predict.yaml")


def pack_path(tag, reverse=False):
    return OBS/("reverse" if reverse else "primary")/(tag+".npz")


def identity(tag, reverse):
    return dict(version=signature(*VERSION), tag=tag, predictor=digest(FILE), reverse=reverse,
                inputs=digest(location("normal" if tag=="cal" else tag).joinpath("index.json")),
                primary=INFO["weight"], auxiliary=V["weight"])


def unpack(tag, reverse=False):
    record = source().read_pack(pack_path(tag, reverse), identity(tag, reverse))
    def select(prefix):
        return {k[len(prefix):]: v for k, v in record.items() if k.startswith(prefix)}
    return select("data_"), select("score_"), select("extra_")


def all_results(reverse=False):
    d, s, m = {}, {}, {}
    for tag in ["cal", "normal", "external", *TAGS, *P["controls"][1:]]:
        d[tag], s[tag], m[tag] = unpack(tag, reverse)
    return d, s, m


def older(a, tag):
    f = old.load("normal" if tag=="cal" else tag)
    if tag in ("cal","normal"):
        f = subset(f, f["fold"]==S["calibration" if tag=="cal" else "test"])
    for key in KEYS:
        check(np.array_equal(a[key], f[key]), (tag, key))
    check(np.array_equal(a["z"], f["initial"]), (tag, "old logits"))
    return {key: f[orig] for key, orig in PRIOR.items()}


def prepare(reverse):
    if not reverse:
        data = design("check", controls=True)
    else:
        data = {}
        for tag in ["cal", "normal", *TAGS, *P["controls"]]:
            a = load("normal" if tag=="cal" else tag)
            data[tag] = subset(a, a["fold"] == S["test" if tag=="cal" else "calibration"])
    check(TAGS == EVAL["groups"], "order")
    n = data["normal"]
    check(not set(data["cal"]["scene"]) & set(n["scene"]), "calibration scenes")
    if not reverse:
        check([int(data[t]["success"].sum()) for t in TAGS]==EVAL["success"], "denominators")
        check((n["label"]!=n["pred"]).sum()==S["wrong"], "natural errors")
    for t in TAGS:
        a = data[t]
        i = np.searchsorted(n["ids"], a["ids"])
        for f in ["label","ids","scene","fold"]:
            check(np.array_equal(n[f][i],a[f]), (t,f))
        check((~a["success"] | ((n["pred"][i]==a["label"]) & (a["pred"]!=a["label"]))).all(), t)
    return augment(data, spatial=False)


def observe(models, reverse):
    params = learned()
    data = prepare(reverse)
    for tag, a in data.items():
        args = {k: a[k] for k in ("c1","c2","c3","signed","deep","pool","z","aux")}
        scores, info = models.score(args)
        ref, _ = frozen_score(a["pool"], a["deep"], a["z"], params)
        np.testing.assert_allclose(scores[NAME], ref, atol=1e-10, rtol=1e-10)
        if not reverse:
            scores.update(older(a, tag))
            for key in ("main_baselines","ablation","extra_baselines"):
                check(set(EVAL[key]) <= set(scores), key)
        x = {k:a[k] for k in [*KEYS,"z","aux","serial"] if k in a}
        arrays = {pre+"_"+k: val for pre, values in [("data", x), ("score", scores), ("extra", info)]
                  for k, val in values.items()}
        source().store_pack(pack_path(tag, reverse), arrays, identity(tag, reverse))
        print("prepared", reverse, tag, len(x["ids"]), flush=True)


def summarize(reverse):
    data, scores, _ = all_results(reverse)
    parts = [frames(data, scores, alpha) for alpha in [P["alpha"], P["tight"]]]
    summary, detail = (pd.concat(v, ignore_index=True) for v in zip(*parts))
    prefix = "reverse_" if reverse else ""
    table(summary, prefix+"summary")
    table(detail, prefix+"detail")
    f = summary[summary.alpha==P["alpha"]]
    preview(f if not reverse else f[f.method.isin([NAME, "direct", "compact", "logits"])])
    if not reverse:
        preview(f[f.method.isin([NAME,"direct","direct_gap","relative_error","compact","logits","head_only",
                                  "spatial","resnet_ridge","signed_md_conf","margin_corrected","symmetric"])], "matched")
        print(detail[(detail.rule=="calibrated") & (detail.alpha==P["alpha"]) & (detail.method==NAME)]
              [["tag","tp","total","tpr","auc"]].round(4).to_string(index=False))
        write(REPORT / "thresholds.json", {r.method: r.threshold for r in f[f.rule=="calibrated"].itertuples()})
    return summary


def main():
    models = Models()
    models.export()
    for reverse in [False, True]:
        observe(models, reverse)
        summarize(reverse)
    write(REPORT/"metadata.json", dict(version=signature(*VERSION), inputs=digest(OUT/"inventory.json"),
                                     weight=INFO["weight"], context=V["weight"], scale=models.s,
                                     fitted=digest(FILE), name=NAME, main=digest(REPORT/"summary.csv"),
                                     criteria=EVAL))


if __name__ == "__main__":
    main()
