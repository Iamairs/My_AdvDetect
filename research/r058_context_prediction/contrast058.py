"""How large is the prediction residual, and can either sign of it change a winner?"""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular

from data058 import config, design, load, check, P
from views058 import prior, augment, trainset
from screen058 import sq
from predict058 import aux_scores, classify
from metrics058 import frames, preview, table
from conditional058 import relative

C = config("contrast.yaml")
EPS = C["eps"]


def instability(z, other):
    """Both ratios are inverse distances to a tie, capped to the unit segment."""
    z, other = z.astype(float), other.astype(float)
    winner = z.argmax(1)
    row = np.arange(len(z))
    gap = z[row, winner, None] - z
    shift = other-z
    decrease = shift-shift[row, winner, None]
    scale = np.maximum(gap, EPS)
    toward = np.maximum((decrease/scale).max(1), 1.0)
    either = np.maximum((np.abs(decrease)/scale).max(1), 1.0)
    return toward, either


class Affine:
    def __init__(self, x, y, penalty=None):
        x, y = x.astype(float), y.astype(float)
        self.mu, self.sd, self.bias = x.mean(0), x.std(0), y.mean(0)
        self.sd[self.sd <= EPS] = 1
        u = (x-self.mu)/self.sd
        reg = C["ridge"] if penalty is None else penalty
        self.chol = cholesky(u.T@u + reg*np.eye(u.shape[1]), lower=True)
        self.weight = cho_solve((self.chol, True), u.T@(y-self.bias))

    def __call__(self, x, variance=False):
        u = (x-self.mu)/self.sd
        pred = u @ self.weight + self.bias
        if not variance:
            return pred
        v = solve_triangular(self.chol, u.T, lower=True)
        return pred, 1+np.square(v).sum(0)


def expanded(z, alt, energy, name, denominator):
    fwd, either = instability(z, alt)
    ways = dict(raw=1, forward=fwd, symmetric=either, simple=1/relative(z)**2)
    return {f"{name}_{d}_{m}": energy / np.maximum(denominator[d], EPS)*ways[m]
            for d in denominator for m in C["arms"]}


def predicted(a, model, head, src):
    p, variance = model(a[src], variance=True)
    alt = classify(p, head)
    denominator = dict(unit=1., predicted=sq(p), predictive=variance)
    check(set(denominator) == set(C["normalization"]), "normalization")
    return expanded(a["z"], alt, sq(a[C["target"]]-p), src, denominator)


def main():
    fit, head, data = trainset(spatial=False), load("head"), augment(design("screen"), spatial=False)
    scale = prior.scale_on_normal(fit["z"], fit["aux"])
    models = {k: Affine(fit[k], fit[C["target"]]) for k in C["contexts"]}
    scores = {}
    for k, a in data.items():
        v = aux_scores(a, scale)
        b = scale * prior.center(a["aux"].astype(float))
        v.update(expanded(a["z"], b, v["direct_raw"], "base", dict(unit=1, predicted=sq(b))))
        for ctx, model in models.items():
            v.update(predicted(a, model, head, ctx))
        scores[k] = v
    for alpha, name in [(P["alpha"], "contrast"), (P["tight"], "tight")]:
        s, detail = frames(data, scores, alpha)
        table(s, name, "screen")
        table(detail, name+"_detail", "screen")
        preview(s if name == "contrast" else s[s.method.isin(["direct", "direct_gap", C["primary"]])], "matched")
        preview(s[s.method.isin(["direct", "direct_gap", C["primary"]])])


if __name__ == "__main__":
    main()
