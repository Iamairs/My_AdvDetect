"""Estimate a normal error scale before using the residual as evidence near a tie."""
import numpy as np
import pandas as pd

from data058 import P, OUT, config, design, load, check, write
from views058 import prior, augment, trainset
from screen058 import matrix, A, sq
from predict058 import classify
from contrast058 import Affine
from mask058 import comparison, visible_groups, M
from metrics058 import frames, preview, table

T = config("tolerance.yaml")


def inputs(a, source):
    if source == "view":
        return a["pool"]
    if source == "compact":
        return a["pool"][:, visible_groups(M["seed"])[0]]
    if source == "logits":
        return a["aux"]
    if source == "single":
        return matrix(a, A["contexts"])
    raise ValueError(source)


def tolerance(z, b):
    i, j = np.triu_indices(z.shape[1], 1)
    error = z.astype(float)-b
    return float(np.median(np.abs(error[:, i]-error[:, j])))


def factors(z, b, tol):
    """Smallest travel needed for an opponent to lead by tol, in either or one direction."""
    z = z.astype(float)
    row, y = np.arange(len(z)), z.argmax(1)
    threshold = np.maximum(z[row, y, None]-z+tol, T["eps"])
    change = b-z
    relative = (change-change[row, y, None])/threshold
    return {"forward": np.maximum(1, relative.max(1)),
            "symmetric": np.maximum(1, np.abs(relative).max(1))}


class Forecast:
    def __init__(self, fit, dev, head, source):
        self.source = source
        self.head = head
        x = inputs(fit, source)
        check(x.shape[1] == T["dimensions"][source], source)
        self.model = Affine(x, fit[T["target"]], T["ridge"])
        self.tol = tolerance(dev["z"], self.predict(dev)[1])

    def predict(self, a):
        h = self.model(inputs(a, self.source))
        return h, classify(h, self.head)

    def score(self, a):
        h, b = self.predict(a)
        energy = sq(h-a[T["target"]])/np.maximum(sq(h), T["eps"])
        scores = {}
        for tag, tol in [("", self.tol), ("_zero", 0.0)]:
            for name, factor in factors(a["z"], b, tol).items():
                scores[self.source+"_"+name+tag] = energy*factor
        return scores


def main():
    data = augment(design("screen"), spatial=False)
    fit, dev = [trainset(T[k], spatial=False) for k in ("fit", "scale")]
    head = load("head")
    scores = comparison(fit, data, head)
    scale = prior.scale_on_normal(fit["z"], fit["aux"])
    tol = tolerance(dev["z"], scale*prior.center(dev["aux"].astype(float)))
    report = dict(direct=tol)
    for tag, a in data.items():
        for key, factor in factors(a["z"], scale*a["aux"].astype(float), tol).items():
            scores[tag]["direct_"+key] = scores[tag]["direct_raw"]*factor
    for source in T["sources"]:
        model = Forecast(fit, dev, head, source)
        report[source] = model.tol
        for tag, a in data.items():
            scores[tag].update(model.score(a))
    print("typical error", report)
    write(OUT/"screen/tolerance.json", report)
    tabs = []
    for alpha in [P["alpha"], P["tight"]]:
        s, detail = frames(data, scores, alpha)
        tabs.append(s)
    result = pd.concat(tabs, ignore_index=True)
    table(result, "tolerance", "screen")
    valid = result[~result.method.str.startswith(("pool_", "aux_"))]
    selected = valid[valid.rule=="matched"][["method","alpha","tpr","external_fpr","wrong_fp"]]
    print(selected.pivot(index="method", columns="alpha").round(4).to_string())
    preview(valid[valid.alpha==P["alpha"]])


if __name__ == "__main__":
    main()
