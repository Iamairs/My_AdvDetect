"""Small clean-trained cross-layer readouts. Only the screening fold is scored here."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp, log_softmax
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from source055 import Archive, P, TAGS, OUT, fit_inputs, require, write


def threshold(v, alpha=None):
    alpha = P["alpha"] if alpha is None else alpha
    i = int(np.ceil((len(v) + 1) * (1 - alpha))) - 1
    require(0 <= i < len(v) and np.isfinite(v).all(), "calibration")
    return np.partition(v, i)[i]


def auc(pos, neg):
    if not len(neg) or not len(pos):
        return np.nan
    rank = rankdata(np.r_[pos, neg])[: len(pos)]
    return (rank.mean() - (len(pos) + 1) / 2) / len(neg)


def screen_sets(normal):
    f = P["folds"]["screen"]
    groups = np.unique(normal["scene"][normal["fold"] == f])
    cal, review = np.array_split(np.random.default_rng(P["seed"]).permutation(groups), 2)
    return cal, review


def metrics(scores, meta, target=None):
    data = []
    wrong = meta["normal"]["pred"] != meta["normal"]["label"]
    for method, v in scores["normal"].items():
        q = threshold(scores["cal"][method], target)

        def fp(tag):
            return np.mean(scores[tag][method] > q)

        info = {
            k: fp(k)
            for k in ("normal", "external", "gaussian4", "speckle", "brightness")
            if k in scores
        }
        ids = meta["normal"]["ids"]
        wrong_fp = (v[wrong] > q).mean() if wrong.any() else np.nan
        for tag in TAGS:
            a = meta[tag]
            x = scores[tag][method][a["success"]]
            idx = np.searchsorted(ids, a["ids"])
            require(np.array_equal(ids[idx], a["ids"]), tag)
            neg = v[idx]
            max_fp = int(np.floor(len(neg) * P["alpha"]))
            scan = np.sort(neg)[len(neg) - max_fp - 1]
            data.append(
                dict(
                    method=method,
                    tag=tag,
                    n=len(x),
                    tp=(x > q).sum(),
                    cut=q,
                    tpr=(x > q).mean(),
                    tpr5=(x > scan).mean(),
                    auc=auc(x, neg),
                    wrong_auc=auc(x, neg[wrong[idx]]),
                    wrong=wrong_fp,
                    **info,
                )
            )
    df = pd.DataFrame(data)
    fields = ["tpr", "tpr5", "auc", "wrong_auc", "wrong", *info.keys()]
    summary = df.groupby("method", sort=False)[fields].mean()
    t = df.pivot(index="method", columns="tag", values="tpr")
    summary["six"] = t[TAGS[:6]].mean(axis=1)
    for k in TAGS[-2:]:
        summary[k] = t[k]
    return df, summary


def competitor(z, y):
    other = z.copy()
    other[np.arange(len(z)), y] = -np.inf
    return other


class Regression:
    def __init__(self, fit, head):
        self.w, self.b = head
        self.mid = StandardScaler().fit(fit["mid"].astype(float))
        x = self.mid.transform(fit["mid"].astype(float))
        self.ridge = Ridge(alpha=P["ridge"]).fit(x, fit["deep"].astype(float))

    def read(self, a):
        h = self.ridge.predict(self.mid.transform(a["mid"].astype(float)))
        return h, h @ self.w.T + self.b

    def scores(self, a):
        pred, u = self.read(a)
        z, h = a["z"], a["deep"]
        y = z.argmax(1)
        i = np.arange(len(z))
        margin = z[i, y] - competitor(z, y).max(1)
        expected = u[i, y] - competitor(u, y).max(1)
        mse = ((h - pred) ** 2).mean(1)
        d = np.linalg.norm(self.w[y, None, :] - self.w[None, :, :], axis=2)
        bounds = (z[i, y, None] - z) / np.maximum(d, 1e-12)
        bounds[i, y] = np.inf
        result = dict(
            mse=mse,
            low_margin=-margin,
            low_confidence=-log_softmax(z, axis=1)[i, y],
            predicted_support=logsumexp(u, axis=1) - u[i, y],
            expected_gap=-expected,
            relative_mse=mse / np.maximum((h**2).mean(1), 1e-12),
            regression_cosine=1
            - (pred * h).sum(1)
            / np.maximum(np.linalg.norm(pred, axis=1) * np.linalg.norm(h, axis=1), 1e-12),
            logit_mse=((z - u) ** 2).mean(1),
            gap_uncertainty=np.sqrt(mse) / np.maximum(bounds.min(1), 1e-12),
        )
        result["mse_confidence"] = mse * np.exp(np.minimum(result["low_confidence"], 50))
        require(set(result) == set(P["screen"]["main"] + P["screen"]["controls"]), "method names")
        return result


def run():
    arc = Archive()
    train, dev = fit_inputs()
    model = Regression(train, arc.head)
    cal, test = screen_sets(arc.rows["normal"])
    report = {"dev_acc": float((model.read(dev)[1].argmax(1) == dev["label"]).mean())}
    raw, ids = {}, {}
    for name in ["cal", "normal", "external", *TAGS]:
        role = "normal" if name == "cal" else name
        sel = np.isin(arc.rows[role]["scene"], cal if name == "cal" else test)
        x, ids[name] = arc.load(role, sel)
        raw[name] = model.scores(x)
        pred = model.read(x)[1].argmax(1)
        report[name] = dict(
            n=len(pred),
            accuracy=float((pred == ids[name]["label"]).mean()),
            agreement=float((pred == ids[name]["pred"]).mean()),
        )
    df, summary = metrics(raw, ids)
    df.to_csv(OUT / "regression.csv", index=False, encoding="utf-8")
    summary.to_csv(OUT / "regression_summary.csv", encoding="utf-8")
    write(OUT / "regression_context.json", report)
    print(report)
    print((summary * 100).round(2).to_string())


if __name__ == "__main__":
    run()
