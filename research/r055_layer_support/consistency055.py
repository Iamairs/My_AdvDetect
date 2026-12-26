"""A secondary classifier on the same amplitude scale. Compare direct PID to prediction differences."""

import numpy as np
import yaml
from scipy.special import log_softmax
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from evaluate055 import load, center, pid, unit
from images055 import unpack
from source055 import HERE, MODEL, TAGS, OUT
from screen055 import metrics

Q = yaml.safe_load((HERE / "consistency.yaml").read_text("utf-8"))


def likelihood(residuals):
    n = residuals.shape[1]
    cov = np.cov(residuals.T)
    return np.linalg.inv(cov + Q["covariance_floor"] * np.trace(cov) / n * np.eye(n))


def scale(fit):
    z, x = map(center, [fit["z"], fit[Q["aux"]]])
    norm = StandardScaler().fit(x)
    model = Ridge(alpha=Q["ridge"]).fit(norm.transform(x), z)
    ratio = np.sqrt(np.sum(z**2) / np.sum(x**2))
    return norm, model, ratio, likelihood(z - model.predict(norm.transform(x)))


def scores(a, params):
    norm, mod, ratio, prec = params
    z, x = map(center, [a["z"], a[Q["aux"]]])
    y = z.argmax(1)
    row = np.arange(len(z))
    main = -log_softmax(z, axis=1)[row, y]
    other = pid(z, x)
    residual = z - mod.predict(norm.transform(x))
    error = (residual**2).mean(1)
    square = (residual @ prec * residual).sum(1)
    centered = ((z - ratio * x) ** 2).mean(1)
    dist = 1 - (unit(z) * unit(x)).sum(1)
    gap = np.sort(z, axis=1)[:, -2:]
    return dict(
        pid=other,
        low_margin=gap[:, 0] - gap[:, 1],
        energy_gap=z.std(1) - ratio * x.std(1),
        centered_mse=centered,
        cosine=dist,
        conditional_mse=error,
        mahalanobis=square,
        support_error=np.log(centered + Q["floor"]) + other,
        margin_error=np.log(centered + Q["floor"]) + main,
        weighted_cosine=np.log(dist + Q["floor"]) + main,
        uncertain=np.log(error + Q["floor"]) + main,
        pid_kl=((np.exp(log_softmax(z, axis=1)) - np.exp(log_softmax(x, axis=1))) * (z - x)).sum(1),
        cosine_pid=np.log(dist + Q["floor"]) + other,
        joint_nll=square / 2 + other,
    )


def run():
    model = MODEL
    params = scale(load(model, "source", "fit"))
    tags = ["normal", "external", *TAGS]
    entries = unpack({t: load(model, "screen", t) for t in tags}, "screen")
    views = {t: scores(a, params) for t, a in entries.items()}
    df, summary = metrics(views, entries)
    df.to_csv(OUT / "consistency.csv", index=False, encoding="utf-8")
    summary.to_csv(OUT / "consistency_summary.csv", encoding="utf-8")
    print((summary * 100).round(2).to_string())


if __name__ == "__main__":
    run()
