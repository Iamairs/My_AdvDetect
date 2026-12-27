"""Single-image scoring. Neither the predictor nor the alarm consumes labels, clean pairs or azimuths."""
import numpy as np

from data058 import config, check, load, OUT, source, signature
from views058 import prior, trainset
from screen058 import NormalDistance, baseline, matrix, A, gap, sq
from predict058 import classify, aux_scores
from contrast058 import Affine, instability
from mask058 import visible_groups
from conditional058 import relative

EVAL = config("evaluation.yaml")
EPS = EVAL["eps"]
NAME = EVAL["primary"]
FILE = OUT / "learned" / "predictor.npz"


def predict(pool, params):
    """Map full visible features to the unobserved teacher embedding. No access to the target."""
    return ((pool-params["mu"])/params["sd"]) @ params["weight"] + params["bias"]


def alarm(target, logits, prediction, forecast_logits):
    """Score and return diagnostics. First is a fraction of a representation displacement."""
    y = logits.astype(float)
    goal = y.argmax(1)
    current = y[np.arange(len(y)), goal, None] - y
    b = forecast_logits.astype(float)
    competitor = b - b[np.arange(len(y)), goal, None]
    crossing = np.divide(current, current+competitor, out=np.ones_like(y), where=competitor>0)
    first = crossing.min(1)
    raw = sq(prediction-target)
    size = np.maximum(sq(prediction), EPS)
    energy = raw/size
    return energy / np.maximum(first, EPS), dict(
        first=first, raw=raw, size=size, relative_error=energy,
        competitor=np.where(first<1, crossing.argmin(1), -1), forecast_class=b.argmax(1),
    )


def frozen_score(pool, deep, z, params):
    pred = predict(pool, params)
    predicted_logits = pred @ params["head_weight"].T + params["head_bias"]
    return alarm(deep, z, pred, predicted_logits)


def learned():
    return source().read_pack(FILE, {"version": signature("model058.py", "evaluation.yaml")})


class Models:
    """Keep all comparison rules on the very same rows and frozen classification heads."""
    def __init__(self):
        fit = trainset(EVAL["fit"], spatial=False)
        self.head = load("head")
        h, p = fit["deep"], fit["pool"]
        check(h.shape[1] == EVAL["hidden"] and p.shape[1] == EVAL["visible"], "dimensions")
        self.s = prior.scale_on_normal(fit["z"], fit["aux"])
        penalty = EVAL["ridge"]
        self.main = Affine(p, h, penalty)
        self.logits = Affine(fit["aux"], h, penalty)
        self.single = Affine(matrix(fit, A["contexts"]), h, penalty)
        self.compact = []
        for seed in EVAL["seeds"]:
            idx = visible_groups(seed)[0]
            self.compact.append((idx, Affine(p[:, idx], h, penalty)))
        y = fit["label"]
        self.means = np.stack([h[y==k].mean(0, dtype=float) for k in np.unique(y)])
        rng = np.random.default_rng(EVAL["checks"]["shuffle_seed"])
        order = np.arange(len(y))
        for c in np.unique(y):
            loc = np.flatnonzero(y==c)
            order[loc] = rng.permutation(loc)
        check(np.array_equal(y[order], y), "class change in permutation")
        self.shuffle = Affine(p, h[order], penalty)
        self.md = NormalDistance(fit["signed"], y)

    def export(self):
        params = {k: getattr(self.main, k) for k in ["mu", "sd", "bias", "weight"]}
        params.update({"head_"+k: v for k, v in self.head.items()})
        source().store_pack(FILE, params, dict(version=signature("model058.py", "evaluation.yaml"),
                                                fit=EVAL["fit"], scale=self.s))

    def score(self, a, full=True):
        """a holds features only; labels and source metadata are used outside this method."""
        z, h, p, b = a["z"].astype(float), a["deep"], a["pool"], a["aux"].astype(float)
        pred = self.main(p)
        alt = classify(pred, self.head)
        s, info = alarm(h, z, pred, alt)
        info.update(estimated_logits=alt, primary=z.argmax(1), auxiliary=b.argmax(1))
        inv = 1/np.maximum(info["first"], EPS)
        energy = info["relative_error"]
        out = {**aux_scores(a, self.s), **baseline(a), NAME: s, "relative_error": energy,
               "raw_error": info["raw"], "raw_path": info["raw"]*inv, "forward_only": 1-info["first"],
               "margin_corrected": energy/relative(z)**2, "symmetric": energy*instability(z, alt)[1],
               "predicted_gap": -gap(alt), "aux_gap": -gap(b)}
        centered = prior.center(alt)
        out["head_only"] = sq(prior.center(z)-centered)/np.maximum(sq(centered), EPS)*inv
        out["direct_relative"] = out["direct"]/np.maximum(sq(self.s*prior.center(b)), EPS)
        out["direct_relative_same"] = out["direct"]/info["size"]
        out["direct_scaled"] = prior.score(z, b, 1.0)

        def from_vector(v):
            return alarm(h, z, v, classify(v, self.head))[0]

        out["logits"] = from_vector(self.logits(b))
        out["class_only"] = from_vector(self.means[b.argmax(1)])
        out["no_pairing"] = from_vector(self.shuffle(p))
        for i, (idx, model) in enumerate(self.compact):
            out["compact" if i==0 else "compact_"+str(i)] = from_vector(model(p[:, idx]))
        if full:
            u = self.single(matrix(a, A["contexts"]))
            single, values = alarm(h, z, u, classify(u, self.head))
            md = self.md(a["signed"], z.argmax(1))
            out.update(single=single, single_error=values["raw"],
                       single_path=values["raw"]/np.maximum(values["first"], EPS),
                       signed_md=md, signed_md_conf=md*(2-1/out["confidence"]))
        check(all(np.isfinite(value).all() for value in out.values()), "invalid score")
        return out, info
