"""Predict normal variation within a category. Controls switch off the class or the image."""
import numpy as np
from scipy.linalg import solve

from data058 import config, load, design, check
from metrics058 import frames, table, preview
from screen058 import A, NormalDistance, dimscale, gap, matrix, sq

B = config("conditional.yaml")


def centers(x, y):
    return np.stack([x[y == c].mean(0) for c in np.unique(y)])


def masks(width):
    indices = np.random.default_rng(B["seed"]).permutation(width)
    for group in np.array_split(indices, B["masks"]):
        yield np.setdiff1d(indices, group), group


class Conditional:
    def __init__(self, fit, key, mode):
        self.key = key
        self.mode = mode
        x, y = matrix(fit, B["context"]), fit[key].astype(float)
        self.group = mode != "full"
        c = fit["label"] if self.group else np.zeros(len(x), dtype=int)
        self.xbar, self.ybar = centers(x, c), centers(y, c)
        self.xsd, self.ysd = dimscale(x), dimscale(y)
        self.read = []
        if mode != "class":
            groups = masks(y.shape[1]) if mode == "channel" else [(np.array([], int), np.arange(y.shape[1]))]
            for visible, target in groups:
                ctx = self.context(x, y, c, visible)
                goal = (y-self.ybar[c])[:, target]
                coef = solve(ctx.T@ctx + A["ridge"]*np.eye(ctx.shape[1]), ctx.T@goal, assume_a="pos")
                self.read.append((visible, target, coef))
        self.white = NormalDistance(y, c) if mode == "class" else NormalDistance(y-self.predict(fit, c))

    def context(self, x, y, c, visible):
        return np.concatenate([(x-self.xbar[c])/self.xsd,
                               (y[:, visible]-self.ybar[c][:, visible])/self.ysd[visible]], 1)

    def predict(self, a, c):
        x, y = matrix(a, B["context"]), a[self.key]
        labels = c if self.group else np.zeros(len(c), dtype=int)
        out = self.ybar[labels].copy()
        for visible, target, coef in self.read:
            out[:, target] += self.context(x, y, labels, visible) @ coef
        return out

    def score(self, a):
        error = a[self.key]-self.predict(a, a["pred"])
        raw = sq(error)
        white = self.white(a[self.key], a["pred"]) if self.mode == "class" else self.white(error)
        return {"mse": raw, "white": white}


def relative(z):
    return np.maximum(-np.expm1(-gap(z)), A["floor"])


def adjustments(a, scores):
    relative_squared = relative(a["z"])**2
    h = a["z"].astype(float)
    confidence = 1 / np.exp(h-h.max(1, keepdims=True)).sum(1)
    out = {}
    for key, v in scores.items():
        out[key] = v
        out[key+"_conf"] = v * (2-confidence)
        out[key+"_gap"] = v / relative_squared
    return out


def main():
    fit, data = load("fit"), design("screen")
    scores = {k: {} for k in data}
    for target in B["targets"]:
        for mode in [*B["controls"], "channel"]:
            model = Conditional(fit, target, mode)
            for tag, a in data.items():
                vals = adjustments(a, model.score(a))
                scores[tag].update({f"{target}_{mode}_{k}": v for k, v in vals.items()})
    summary, detail = frames(data, scores)
    table(summary, "conditional", "screen")
    table(detail, "conditional_detail", "screen")
    preview(summary, "matched")


if __name__ == "__main__":
    main()
