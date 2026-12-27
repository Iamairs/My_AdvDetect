"""Each visible channel mask predicts the entire frozen target, without seeing it."""
import numpy as np
import pandas as pd

from data058 import P, load, config, design, check
from views058 import prior, trainset, augment
from predict058 import aux_scores
from contrast058 import Affine, predicted, classify, sq, EPS, instability
from conditional058 import relative
from metrics058 import frames, preview, table

M = config("mask.yaml")


def visible_groups(seed, parts=None):
    return np.split(np.random.default_rng(seed).permutation(M["width"]), parts or M["parts"])


def consensus(z, alt):
    """Require the change in a given gap to have the same sign for every prediction."""
    y, row = z.argmax(1), np.arange(len(z))
    gap = z[row, y, None].astype(float)-z
    diff = alt-z
    shift = diff-diff[:, row, y, None]
    lo, hi = shift.min(0), shift.max(0)
    return np.maximum(1, (np.maximum(lo, -hi)/np.maximum(gap, EPS)).max(1))


class Masked:
    def __init__(self, fit, seed, parts=None):
        self.groups = visible_groups(seed, parts)
        self.predictors = [Affine(fit[M["context"]][:, g], fit[M["target"]], M["ridge"]) for g in self.groups]

    def __call__(self, context):
        return np.stack([f(context[:, g]) for g, f in zip(self.groups, self.predictors, strict=True)])

    def evaluate(self, a, head):
        preds = self(a[M["context"]])
        alt = classify(preds, head)
        obs = a[M["target"]].astype(float)
        z = a["z"].astype(float)
        energy = sq(preds-obs)/np.maximum(sq(preds), EPS)
        fwd, sym = (np.stack(u) for u in zip(*(instability(z, other) for other in alt)))
        sf, ss = energy*fwd, energy*sym
        avg = preds.mean(0)
        raw = sq(avg-obs)/np.maximum(sq(avg), EPS)
        f0, s0 = instability(z, alt.mean(0))
        return dict(
            all_forward=sf.min(0), all_symmetric=ss.min(0), all_raw=energy.min(0),
            one_forward=sf[0], one_symmetric=ss[0], one_raw=energy[0],
            mean_forward=raw*f0, mean_symmetric=raw*s0, mean_raw=raw, mean_gap=raw/relative(z)**2,
            average=sf.mean(0), average_symmetric=ss.mean(0), average_raw=energy.mean(0),
            range=raw*consensus(z, alt),
        )


def comparison(fit, data, head):
    scale = prior.scale_on_normal(fit["z"], fit["aux"])
    models = {k: Affine(fit[k], fit["deep"]) for k in ["pool", "aux"]}
    def score(a):
        v = aux_scores(a, scale)
        for src, model in models.items():
            x = predicted(a, model, head, src)
            v.update({k.replace("_predicted", ""): s for k, s in x.items() if "_predicted_" in k})
        return v
    return {tag: score(a) for tag, a in data.items()}


def main():
    fit, head = trainset(spatial=False), load("head")
    data = augment(design("screen"), spatial=False)
    controls = comparison(fit, data, head)
    rows = []
    for seed in [M["seed"], *M["check_seeds"]]:
        bank = Masked(fit, seed)
        scores = {k: {**controls[k], **bank.evaluate(a, head)} for k, a in data.items()}
        for alpha in (P["alpha"], P["tight"]):
            s, detail = frames(data, scores, alpha)
            rows.append(s.assign(seed=seed))
            if seed == M["seed"] and alpha == P["alpha"]:
                preview(s, "matched")
                preview(s[s.method.isin(["all_forward", "mean_forward", "all_symmetric", "range", "pool_forward"])])
                table(detail, "mask_detail", "screen")
    tab = pd.concat(rows, ignore_index=True)
    table(tab, "mask", "screen")
    cut = tab[(tab.rule=="matched") & (tab.alpha == P["alpha"])]
    print(cut.groupby("method")[["tpr", "external_fpr"]].agg(["mean","min","max"]).round(4))


if __name__ == "__main__":
    main()
