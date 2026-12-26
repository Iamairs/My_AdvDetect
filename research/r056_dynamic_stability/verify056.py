"""Independent checks from raw track arrays to the two evaluation protocols."""

import argparse
import math

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from base056 import P, TAGS, OUT, HERE, ROOT, read, write, digest, check
from capture056 import E, I, path, noise_group
from readout056 import dataset, REPORT, PAPER, PROJECT, READ, NORMS

FIVE = PAPER["matched"]


def features(a, norm):
    axes = [norm] if norm in I["norms"] else NORMS["order"]
    return np.concatenate(
        [
            a["features"][..., I["norms"].index(metric)].reshape(len(a["ids"]), -1)
            for metric in axes
        ],
        axis=1,
    ).astype(np.float64)


def selected(d, tag, group, current):
    a = d[tag]
    ids = a["ids"]
    ok = (d["normal"]["pred"][ids] == a["label"]) & (a["pred"] != a["label"])
    if not current:
        ok &= a["historical_success"]
        np.testing.assert_array_equal(ok, a["success"])
    rows = np.flatnonzero(ok & group[ids])
    base = ids[rows]
    noise = noise_group(tag)
    lookup = {i: j for j, i in enumerate(d[noise]["ids"])}
    idx = np.asarray([lookup[i] for i in base])
    return base, idx, rows


def refit(data, x, tags, group, current):
    ix = {t: selected(data, t, group, current) for t in tags}
    before = np.vstack([x["normal"][ix[t][0]] for t in tags])
    noisy = np.vstack([x[noise_group(t)][ix[t][1]] for t in tags])
    after = np.vstack([x[t][ix[t][2]] for t in tags])
    v = np.vstack([before, noisy, after])
    labels = np.repeat([0, 0, 1], len(after))
    scale = StandardScaler()
    z = scale.fit_transform(v)
    clf = LogisticRegression(
        solver=READ["solver"],
        C=READ["C"],
        random_state=READ["seed"],
        tol=READ["tolerance"],
        max_iter=READ["max_iter"],
    )
    clf.fit(z, labels)
    return scale, clf, len(after)


def auc(positive, negative):
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    return roc_auc_score(y, np.r_[positive, negative])


def verify_tracks(data, mode):
    total = 0
    max_difference = 0.0
    for name, a in data.items():
        parent = read(path("signed", name).with_suffix(".json"))
        rec = read(path(mode, name).with_suffix(".json"))
        check(rec["pixels"] == parent["pixels"], ("input", name))
        np.testing.assert_array_equal(a["initial"].argmax(1), a["pred"])
        if name in TAGS or name in ("normal", "external"):
            np.testing.assert_array_equal(a["archived_pred"], a["pred"])
        h, c = a["holes"], a["coverage"]
        check(h.min() >= math.ceil(P["mask_fraction"] * 128**2), "small mask")
        check(np.array_equal(h[:, 0], c[:, 0]) and (np.diff(c) >= 0).all(), "invalid union")
        check((np.diff(c) <= h[:, 1:]).all() and (c >= h).all(), "implausible size")
        if mode == "fixed":
            if "derived_by" in rec:
                check(
                    rec["derived_by"] == digest(HERE / "fixed056.py")
                    and rec["from_signed"] == parent["sha256"],
                    "fixed source",
                )
            for k in ["holes", "coverage", "features", "logits"]:
                check((a[k] == a[k][:, :1]).all(), ("fixed recurrence", name, k))
        if mode == "random":
            check((h == math.ceil(P["mask_fraction"] * 128**2)).all(), "random draw count")
        # Recompute all output distances in double precision from the archived logits.
        delta = a["logits"].astype(float) - a["initial"][:, None, None, :]
        ref = np.stack([np.sqrt((delta**2).sum(-1)), abs(delta).sum(-1), abs(delta).max(-1)], -1)
        z = a["features"][:, :, 1]
        np.testing.assert_allclose(z, ref, rtol=2e-6, atol=2e-6)
        max_difference = max(max_difference, float(abs(z - ref).max()))
        total += len(z)
    return dict(
        inputs=total,
        packs=len(data),
        logit_distances=total * I["loops"] * 6,
        max_absolute_error=max_difference,
    )


def verify_paper(d, frame, x, folds, variant):
    n = 0
    for source in frame.source.unique():
        for f in range(PAPER["folds"]):
            test = folds == f
            scale, clf, m = refit(d, x, [source], ~test, True)
            for row in frame[(frame.fold == f) & (frame.source == source)].itertuples():
                tag = row.tag
                good, noisy, bad = selected(d, tag, test, True)
                values = np.vstack([x[tag][bad], x["normal"][good], x[noise_group(tag)][noisy]])
                s = clf.decision_function(scale.transform(values))
                count = len(bad)
                check((m, count, 2 * count) == (row.fit, row.n, row.negatives), "holdout size")
                np.testing.assert_allclose(
                    [
                        auc(s[:count], s[count:]),
                        auc(s[:count], s[count : 2 * count]),
                        auc(s[:count], s[2 * count :]),
                    ],
                    [row.auc, row.vs_clean, row.vs_noisy],
                    rtol=1e-9,
                    atol=1e-9,
                    err_msg=str((variant, source, f, tag)),
                )
                n += 1
    return n


def verify_project(d, frame, x, mode, norm):
    total = 0
    n = d["normal"]
    fit, cal, test = [n["fold"] == PROJECT[k] for k in ("train", "calibrate", "test")]
    for source in frame.source.unique():
        sources = PROJECT["pooled"] if source == "pooled" else [source]
        scale, clf, m = refit(d, x, sources, fit, False)
        scores = {t: clf.decision_function(scale.transform(a)) for t, a in x.items()}
        normal = scores["normal"]
        if mode == "signed":
            meta = read(OUT / "detectors" / norm / (source + ".json"))
            params = meta["parameters"]
            np.testing.assert_allclose(params["coefficient"], clf.coef_[0], rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(params["intercept"], clf.intercept_[0], atol=1e-8)
            np.testing.assert_allclose(params["scale"], scale.scale_)
            np.testing.assert_allclose(params["mean"], scale.mean_)
            check(
                all(meta["input_packs"][t] == digest(path(mode, t)) for t in d), "saved head inputs"
            )
        for row in frame[frame.source == source].itertuples():
            tag = row.tag
            a = d[tag]
            alpha = row.alpha
            calcut = sorted(normal[cal])[math.ceil((cal.sum() + 1) * (1 - alpha)) - 1]
            scan = sorted(normal[test])[-1 - math.floor(test.sum() * alpha)]
            if mode == "signed":
                np.testing.assert_allclose(
                    meta["threshold_log_odds"][str(alpha)], calcut, atol=1e-8
                )
            _, noise, bad = selected(d, tag, test, False)
            neg = normal[a["ids"][a["fold"] == PROJECT["test"]]]
            pos = scores[tag][bad]
            wrong = n["label"] != n["pred"]
            pred = a["logits"][bad, :, 0].argmax(2)
            stays = (pred == a["pred"][bad, None]).all(1)
            mis = (pred != a["label"][bad, None]).all(1)
            counts = dict(
                fit=m,
                n=len(pos),
                neg_n=len(neg),
                tp=(pos > calcut).sum(),
                fp=(normal[test] > calcut).sum(),
                wrong_fp=(normal[test & wrong] > calcut).sum(),
                stable=stays.sum(),
                stable_tp=(pos[stays] > calcut).sum(),
                always_wrong=mis.sum(),
                always_wrong_tp=(pos[mis] > calcut).sum(),
                calibrated=(normal[cal] > calcut).sum(),
                scan_fp=(normal[test] > scan).sum(),
            )
            for ctrl in ("external", *E["noise"]["additional"]):
                if ctrl in d:
                    check(d[ctrl]["fold"].shape == scores[ctrl].shape, ctrl)
                    counts[ctrl + "_fp"] = (
                        scores[ctrl][d[ctrl]["fold"] == PROJECT["test"]] > calcut
                    ).sum()
            for field, val in counts.items():
                check(
                    getattr(row, field) == val,
                    (mode, norm, source, tag, field, getattr(row, field), val),
                )
            np.testing.assert_allclose(
                [row.cut, row.auc, row.tpr, row.common_tpr_at_fpr, row.noisy],
                [
                    calcut,
                    auc(pos, neg),
                    np.mean(pos > calcut),
                    np.mean(pos > scan),
                    np.mean(scores[noise_group(tag)][noise] > calcut),
                ],
                rtol=1e-8,
                atol=1e-8,
            )
            total += 1
    return total


def verify(mode):
    folder = REPORT / mode
    tags = TAGS if mode == "signed" else FIVE
    extras = ["external", *E["noise"]["additional"]] if mode == "signed" else ["external"]
    data = dataset(mode, tags, extras)
    checked = verify_tracks(data, mode)
    h = pd.read_csv(folder / "project.csv", encoding="utf-8")
    p = pd.read_csv(folder / "paper.csv", encoding="utf-8")
    splits = pd.read_csv(folder / "scenes.csv", encoding="utf-8", dtype={"scene": str})
    np.testing.assert_array_equal(splits.scene, data["normal"]["scene"])
    np.testing.assert_array_equal(splits.project_fold, data["normal"]["fold"])
    check(splits.groupby("scene").paper_fold.nunique().max() == 1, "paper scene")
    check(splits.groupby("scene").project_fold.nunique().max() == 1, "project scene")
    checked["project_rows"] = 0
    checked["paper_rows"] = 0
    for norm in NORMS["compare"]:
        key = "full" if norm == I["primary"] else "full_" + norm
        x = {name: features(a, norm) for name, a in data.items()}
        a = h[h.variant == key]
        b = p[p.variant == key]
        check(
            len(a) == len(tags) * len(PROJECT["fpr"]) * (4 if mode == "signed" else 3),
            "project table size",
        )
        check(len(b) == len(tags) * 2 * PAPER["folds"], "paper table size")
        checked["paper_rows"] += verify_paper(data, b, x, splits.paper_fold.to_numpy(), key)
        checked["project_rows"] += verify_project(data, a, x, mode, norm)
    checked.update(
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        report_files={f.name: digest(f) for f in sorted(folder.glob("*.csv"))},
        verifier=digest(HERE / "verify056.py"),
    )
    write(REPORT / "audit" / (mode + ".json"), checked)
    print(mode, {k: v for k, v in checked.items() if k != "report_files"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="+", choices=["signed", "random", "fixed", "joint"])
    which = parser.parse_args().mode
    paper = ROOT / P["paper"]
    if paper.is_file():
        check(digest(paper) == P["paper_sha"], "reference file changed")
    for mode in which:
        verify(mode)
