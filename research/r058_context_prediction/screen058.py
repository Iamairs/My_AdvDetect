"""Small, closed-form experiment in masked contexts for a shared hidden target."""
import numpy as np
from scipy.linalg import solve, cholesky, solve_triangular

from data058 import OUT, config, design, load, signature, write, check
from metrics058 import frames, preview, table

A = config("screen.yaml")


def dimscale(x):
    scale = x.std(0, ddof=1)
    return np.where(scale > A["floor"], scale, 1.0)


def sq(x):
    return np.square(x).mean(-1)


def gap(z):
    top = np.partition(z.astype(float), -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def matrix(a, keys):
    return np.concatenate([a[k] for k in keys], axis=1).astype(float)


class Predictor:
    """Predictor sees only pooled visible blocks. The entire target block is withheld."""
    def __init__(self, a, keys, y):
        self.keys = keys
        x = matrix(a, keys)
        self.mu, self.sd = x.mean(0), x.std(0)
        self.sd[self.sd <= A["floor"]] = 1
        x = (x - self.mu) / self.sd
        self.bias = y.mean(0)
        self.coef = solve(x.T @ x + A["ridge"] * np.eye(x.shape[1]), x.T @ (y-self.bias), assume_a="pos")

    def __call__(self, a):
        return (matrix(a, self.keys)-self.mu)/self.sd @ self.coef + self.bias


class NormalDistance:
    """Shared shrinkage covariance on standardized coordinates, optionally within class."""
    def __init__(self, x, y=None):
        x = x.astype(float)
        self.sd = dimscale(x)
        h = x / self.sd
        if y is None:
            self.mu = h.mean(0)
            diff = h - self.mu
            dof = len(x)-1
        else:
            check(np.array_equal(np.unique(y), np.arange(int(y.max())+1)), "missing class")
            self.mu = np.stack([h[y == c].mean(0) for c in np.unique(y)])
            diff = h-self.mu[y]
            dof = len(x)-len(self.mu)
        cov = diff.T @ diff / dof + A["white"] * np.eye(h.shape[1])
        self.chol = cholesky(cov, lower=True)

    def __call__(self, x, y=None):
        d = x/self.sd - (self.mu if y is None else self.mu[y])
        return sq(solve_triangular(self.chol, d.T, lower=True).T) * x.shape[1]


def baseline(a):
    z = a["z"].astype(float)
    return {"margin": -gap(z), "confidence": np.exp(z - z.max(1, keepdims=True)).sum(1)}


class Context:
    def __init__(self, fit, dev, target):
        self.key = target
        y = fit[target].astype(float)
        self.direct = Predictor(fit, A["contexts"], y)
        self.predictors = [Predictor(fit, keys, y) for keys in A["masks"]]
        self.md = NormalDistance(y, fit["label"])
        self.center = y.mean(0)
        err, _ = self.errors(fit)
        self.white = {k: NormalDistance(e) for k, e in err.items()}
        err, spread = self.errors(dev)
        h = self.logs(spread)
        residual = self.logs(sq(err["masked"]))
        self.slope, self.intercept = np.polyfit(h, residual, 1)
        self.stats = dict(slope=float(self.slope), log_correlation=float(np.corrcoef(h, residual)[0, 1]),
                          null=float(sq(dev[target]-self.center).mean()),
                          **{k: float(sq(v).mean()) for k, v in err.items()})

    @staticmethod
    def logs(x):
        return np.log(np.maximum(x, A["floor"]))

    def errors(self, a):
        predictions = np.stack([p(a) for p in self.predictors])
        average = predictions.mean(0)
        return (dict(ridge=a[self.key]-self.direct(a), masked=a[self.key]-average),
                sq(predictions-average).mean(0))

    def scores(self, a):
        err, spread = self.errors(a)
        scores = dict(center=sq(a[self.key]-self.center), md=self.md(a[self.key], a["pred"]),
                      spread=spread, reliability=self.logs(sq(err["masked"])) -
                      self.intercept - self.slope*self.logs(spread))
        for k, residual in err.items():
            scores[k] = sq(residual)
            scores[k+"_white"] = self.white[k](residual)
        return {self.key+"_"+k: v for k, v in scores.items()}


def main():
    fit, dev, data = load("fit"), load(A["calibration_of_spread"]), design("screen")
    scores = {k: baseline(a) for k, a in data.items()}
    audit = dict(version=signature("screen.yaml", "screen058.py", "metrics058.py"))
    for target in A["targets"]:
        model = Context(fit, dev, target)
        audit[target] = model.stats
        print(target, model.stats, flush=True)
        for k, a in data.items():
            scores[k].update(model.scores(a))
    summary, detail = frames(data, scores)
    preview(summary, "matched")
    preview(summary)
    table(summary, "summary", "screen")
    table(detail, "detail", "screen")
    write(OUT / "screen/context.json", audit)


if __name__ == "__main__":
    main()
