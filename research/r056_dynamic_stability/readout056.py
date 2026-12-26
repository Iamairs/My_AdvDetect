"""Leakage-controlled DSS training and evaluation. Class 1 always denotes anomalous."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import log_softmax, expit
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from base056 import P, OUT, check, config
from capture056 import E, I, get, noise_group

PAPER = E["paper"]
PROJECT = E["project"]
READ = E["readout"]
MAIN = I["primary"]
SOURCE = PAPER["source"]
REPORT = OUT / "report"
NORMS = config("norms056.yaml")


def save(name, df):
    file = REPORT / (name + ".csv")
    file.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(file, index=False, encoding="utf-8", float_format="%.12g")


def auc(x, y):
    """Probability that a positive outscores a negative. Half credit for ties."""
    if not len(x) or not len(y):
        return np.nan
    return (rankdata(np.r_[x, y])[: len(x)].mean() - (len(x) + 1) / 2) / len(y)


def threshold(v, alpha):
    n = int(np.ceil((len(v) + 1) * (1 - alpha)))
    check(0 < n <= len(v) and np.isfinite(v).all(), "calibration")
    return float(np.partition(v, n - 1)[n - 1])


def scan(v, alpha):
    """A post-hoc ROC comparison only. The independent threshold never uses these scores."""
    i = len(v) - int(np.floor(len(v) * alpha)) - 1
    return np.partition(v, i)[i]


def partition(normal):
    scenes = np.unique(normal["scene"])
    order = np.random.default_rng(PAPER["seed"]).permutation(scenes)
    groups = np.array_split(order, PAPER["folds"])
    check(abs(1 - 1 / len(groups) - PAPER["train_fraction"]) < 1e-10, "partition")
    lookup = {g: j for j, values in enumerate(groups) for g in values}
    return np.asarray([lookup[g] for g in normal["scene"]])


def align(n, a, q):
    ids = a["ids"]
    check(np.array_equal(n["ids"], np.arange(len(n["ids"]))), "normal ID order")
    check(
        len(np.unique(ids)) == len(ids) and (ids >= 0).all() and (ids < len(n["ids"])).all(),
        "indices",
    )
    noise_index = ids if len(q["ids"]) == len(n["ids"]) else np.arange(len(ids))
    for key in ["ids", "fold", "label", "scene"]:
        check(np.array_equal(a[key], n[key][ids]), ("normal mismatch", key))
        check(np.array_equal(a[key], q[key][noise_index]), ("noise mismatch", key))
    check(
        np.array_equal(a["success"], a["historical_success"] & (a["pred"] != a["label"])),
        "attack sample",
    )
    check(np.all((n["pred"][ids] == a["label"])[a["success"]]), "unclean source")
    return ids, noise_index


def dataset(mode, tags, extra=()):
    roles = list(dict.fromkeys(["normal", *tags, *map(noise_group, tags), *extra]))
    if mode == "joint":
        from joint_capture056 import read_joint

        data = {t: read_joint(t) for t in roles}
    else:
        data = {t: get(mode, t) for t in roles}
    n = data["normal"]
    check(np.array_equal(np.bincount(n["fold"]), P["normal_n"]), "normal counts")
    for i in range(3):
        check(
            not set(n["scene"][n["fold"] == i]) & set(n["scene"][n["fold"] != i]), "scene leakage"
        )
    for tag in tags:
        align(n, data[tag], data[noise_group(tag)])
    for t in extra:
        for j in range(3):
            check(
                set(data[t]["scene"][data[t]["fold"] == j]) <= set(n["scene"][n["fold"] == j]),
                "control scenes",
            )
    return data


def current_predictions(data, tags):
    """Paper selection uses this classifier call alone. Keep archived intersections intact."""
    result = dict(data)
    for tag in tags:
        a = data[tag]
        success = (data["normal"]["pred"][a["ids"]] == a["label"]) & (a["pred"] != a["label"])
        check(np.all(~a["success"] | success), ("inconsistent selection", tag))
        result[tag] = dict(a, success=success)
    return result


def select_features(a, variant="full", norm=MAIN, steps=None):
    steps = I["loops"] if steps is None else steps
    check(1 <= steps <= I["loops"], "prefix")
    if norm == NORMS["combined"]:
        check(variant in NORMS["variants"], "unknown joint readout")
        return np.concatenate(
            [select_features(a, variant, distance, steps) for distance in NORMS["order"]], axis=1
        )
    x = a["features"][:, :steps, :, :, I["norms"].index(norm)]
    if variant == "full":
        v = x
    elif variant == "pixels":
        v = x[:, :, 0]
    elif variant == "logits":
        v = x[:, :, 1]
    elif variant == "composed":
        v = x[:, :, :, 0]
    elif variant == "generated":
        v = x[:, :, :, 1]
    elif variant == "first":
        v = x[:, 0]
    elif variant == "last":
        v = x[:, -1]
    elif variant == "raw_logits":
        v = a["initial"]
    elif variant == "label_change":
        v = (a["logits"][:, :steps, 0].argmax(-1) != a["pred"][:, None]).mean(1)
    elif variant == "confidence":
        v = -log_softmax(a["initial"].astype(float), axis=1).max(1)
    elif variant == "margin":
        pair = np.sort(a["initial"].astype(float), axis=1)[:, -2:]
        v = pair[:, 0] - pair[:, 1]
    else:
        raise ValueError(variant)
    return v.reshape(len(x), -1).astype(float)


@dataclass
class Triplet:
    pos: np.ndarray
    clean: np.ndarray
    noisy: np.ndarray
    ids: np.ndarray


def triplet(data, values, tag, allowed):
    """Only use the same classifier-correct source IDs for all three categories."""
    a = data[tag]
    t = noise_group(tag)
    idx = a["ids"]
    keep = a["success"] & allowed[idx]
    base = idx[keep]
    noise_idx = base if len(data[t]["ids"]) == len(allowed) else np.flatnonzero(keep)
    check(len(base) > 0, "empty sample")
    return Triplet(values[tag][keep], values["normal"][base], values[t][noise_idx], base)


def fit_classifier(triples):
    pos = np.concatenate([x.pos for x in triples])
    clean = np.concatenate([x.clean for x in triples])
    noisy = np.concatenate([x.noisy for x in triples])
    x = np.concatenate([clean, noisy, pos])
    y = np.r_[np.zeros(len(clean) + len(noisy), int), np.ones(len(pos), int)]
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(
        solver=READ["solver"],
        C=READ["C"],
        max_iter=READ["max_iter"],
        tol=READ["tolerance"],
        random_state=READ["seed"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(scaler.transform(x), y)
    check(np.array_equal(clf.classes_, [0, 1]), "orientation")
    return dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coefficient=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
    )


def decision(v, head):
    return ((v - np.asarray(head["mean"])) / np.asarray(head["scale"])) @ np.asarray(
        head["coefficient"]
    ) + head["intercept"]


def scores(data, values, train, tags, variant):
    if variant in ("margin", "confidence", "label_change"):
        return {t: v[:, 0] for t, v in values.items()}, None, 0
    triples = [triplet(data, values, t, train) for t in tags]
    head = fit_classifier(triples)
    output = {t: decision(v, head) for t, v in values.items()}
    check(all(np.isfinite(v).all() for v in output.values()), "readout")
    return output, head, sum(len(x.ids) for x in triples)


def paper_result(data, values, targets, source, variant, held):
    n = data["normal"]
    fit = ~held
    z, _, m = scores(data, values, fit, [source], variant)
    rows = []
    for tag in targets:
        group = triplet(data, z, tag, held)
        x = group.pos
        rows.append(
            dict(
                tag=tag,
                source=source,
                n=len(x),
                fit=m,
                negatives=2 * len(x),
                auc=auc(x, np.r_[group.clean, group.noisy]),
                vs_clean=auc(x, group.clean),
                vs_noisy=auc(x, group.noisy),
                auroc_probability=auc(expit(x), expit(np.r_[group.clean, group.noisy])),
                scenes=len(np.unique(n["scene"][group.ids])),
            )
        )
    return rows


def project_result(data, values, targets, source, variant, alphas=None):
    n = data["normal"]
    fit = n["fold"] == PROJECT["train"]
    cal = n["fold"] == PROJECT["calibrate"]
    held = n["fold"] == PROJECT["test"]
    check(np.all(fit.astype(int) + cal + held == 1), "separation")
    tags = PROJECT["pooled"] if source == "pooled" else [source]
    z, head, m = scores(data, values, fit, tags, variant)
    rows = []
    flags = {}
    clean = z["normal"]
    natural = n["label"] != n["pred"]
    for alpha in alphas or PROJECT["fpr"]:
        cut = threshold(clean[cal], alpha)
        common_scan = scan(clean[held], alpha)
        common = dict(
            source=source,
            fit=m,
            variant=variant,
            alpha=alpha,
            cut=cut,
            cal_n=cal.sum(),
            calibrated=int((clean[cal] > cut).sum()),
            normal_n=held.sum(),
            fp=int((clean[held] > cut).sum()),
            normal=np.mean(clean[held] > cut),
            common_scan=common_scan,
            scan_fp=int((clean[held] > common_scan).sum()),
            wrong_n=int((natural & held).sum()),
            wrong_fp=int((clean[natural & held] > cut).sum()),
        )
        for ctrl in ["external", *E["noise"]["additional"]]:
            if ctrl in data:
                s = z[ctrl][data[ctrl]["fold"] == PROJECT["test"]]
                common[ctrl] = np.mean(s > cut)
                common[ctrl + "_n"] = len(s)
                common[ctrl + "_fp"] = int((s > cut).sum())
        for tag in targets:
            a = data[tag]
            group = triplet(data, z, tag, held)
            x = group.pos
            base = a["ids"][a["fold"] == PROJECT["test"]]
            neg = clean[base]
            y = a["label"][a["success"] & (a["fold"] == PROJECT["test"])]
            pred = a["logits"][a["success"] & (a["fold"] == PROJECT["test"])].argmax(-1)
            original = a["pred"][a["success"] & (a["fold"] == PROJECT["test"])]
            check(len(y) == len(x), "alignment")
            stable = (pred[:, :, 0] == original[:, None]).all(1)
            still = (pred[:, :, 0] != y[:, None]).all(1)
            flagged = x > cut
            rows.append(
                dict(
                    **common,
                    tag=tag,
                    n=len(x),
                    tp=flagged.sum(),
                    tpr=flagged.mean(),
                    neg_n=len(neg),
                    auc=auc(x, neg),
                    wrong_auc=auc(x, neg[natural[base]]),
                    neg_wrong_n=natural[base].sum(),
                    tpr_at_fpr=np.mean(x > scan(neg, alpha)),
                    common_tpr_at_fpr=np.mean(x > common_scan),
                    noisy=np.mean(group.noisy > cut),
                    matched_clean=np.mean(group.clean > cut),
                    matched_auc=auc(x, np.r_[group.clean, group.noisy]),
                    stable=stable.sum(),
                    stable_tp=flagged[stable].sum(),
                    always_wrong=still.sum(),
                    always_wrong_tp=flagged[still].sum(),
                    final_correct=(pred[:, -1, 0] == y).sum(),
                    final_wrong_tp=flagged[pred[:, -1, 0] != y].sum(),
                    generated_correct=(pred[:, -1, 1] == y).sum(),
                )
            )
        flags[str(alpha)] = cut
    return rows, z, head, flags


def representation(data, variant="full", norm=MAIN, steps=None):
    return {k: select_features(a, variant, norm, steps) for k, a in data.items()}
