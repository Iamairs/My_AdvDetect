"""Hidden teacher tiles predicted by a frozen complementary encoder and one common map."""
import numpy as np
from scipy.linalg import solve

from data058 import design, load, config, check, write, signature, OUT
from screen058 import sq, baseline, Predictor, A
from views058 import V, trainset, augment, prior
from metrics058 import frames, table, preview
from conditional058 import relative

Q = config("predict.yaml")


def tile(h, full=False):
    n, p, dim = h.shape
    m, g = Q["blocks"], V["grid"]
    check(g % m == 0 and p == g*g, "tile count")
    if full:
        return h.mean(1, keepdims=True, dtype=float)
    return h.reshape(n, m, g//m, m, g//m, dim).mean((2, 4), dtype=float).reshape(n, m*m, dim)


def context(h, mode):
    obs = tile(h, mode == "whole")
    if mode == "complementary":
        obs = (obs.sum(1, keepdims=True)-obs)/(obs.shape[1]-1)
    return obs


class LinearView:
    def __init__(self, fit, mode):
        self.mode = mode
        x = context(fit["context"], mode)
        y = tile(fit["teacher"], mode == "whole")
        self.x0, self.y0 = x.mean(0), y.mean(0)
        h = (x - self.x0).reshape(-1, x.shape[-1])
        r = (y - self.y0).reshape(-1, y.shape[-1])
        self.sd = h.std(0)
        self.sd[self.sd < Q["floor"]] = 1
        h /= self.sd
        self.coef = solve(h.T@h + Q["ridge"]*np.eye(h.shape[1]), h.T@r, assume_a="pos")

    def local(self, h):
        return (context(h, self.mode)-self.x0)/self.sd @ self.coef + self.y0

    def predict(self, a):
        return self.local(a["context"]).mean(1)


def classify(h, head):
    return h @ head["weight"].T + head["bias"]


def readout(a, pred, head, name):
    b = classify(pred, head)
    e, t, _ = prior.segment(a["z"], b, 1.0)
    t = np.maximum(t, Q["floor"])
    gap2 = relative(a["z"])**2
    scores = {}
    for label, raw in [("feature", sq(a["deep"]-pred)), ("evidence", e)]:
        key = name+"_"+label
        scores.update({key: raw, key+"_path": raw/t, key+"_gap": raw/gap2})
    scores[name+"_first"] = 1-t
    return scores


def aux_scores(a, scale):
    c = prior.controls(a["z"], a["aux"], scale)
    return {"direct": c["energy_over_first"], "direct_raw": c["energy"],
            "direct_gap": c["relative_margin"], "pid": c["pid"]}


def main():
    fit, dev, head = trainset(), trainset("dev"), load("head")
    data = augment(design("screen"))
    scale = prior.scale_on_normal(fit["z"], fit["aux"])
    audit = dict(scale=scale, version=signature("predict.yaml", "predict058.py", "views.yaml", "views058.py"))
    single = Predictor(fit, A["contexts"], fit["deep"].astype(float))
    scores = {k: {**aux_scores(a, scale), **baseline(a), **readout(a, single(a), head, "single")}
              for k, a in data.items()}
    for mode in Q["models"]:
        model = LinearView(fit, mode)
        pred = model.predict(dev)
        stats = dict(mse=sq(dev["deep"]-pred).mean(), accuracy=(classify(pred, head).argmax(1)==dev["label"]).mean())
        audit[mode] = {k: float(v) for k, v in stats.items()}
        print(mode, audit[mode])
        for k, a in data.items():
            local = model.local(a["context"])
            scores[k].update(readout(a, local.mean(1), head, mode))
            if mode != "whole":
                scores[k][mode+"_local"] = sq(tile(a["teacher"])-local).mean(1)
    summary, detail = frames(data, scores)
    table(summary, "views", "screen")
    table(detail, "views_detail", "screen")
    write(OUT/"screen/views.json", audit)
    preview(summary, "matched")
    preview(summary[summary.method.str.contains("path|direct|pid")])


if __name__ == "__main__":
    main()
