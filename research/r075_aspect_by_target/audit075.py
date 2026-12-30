"""用原始图号、协方差特征分解、显式向量重建和 sklearn 复算结果。"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.linalg import svd
from sklearn.metrics import roc_curve, auc
from threadpoolctl import threadpool_limits

import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import score075 as sc
import measure075 as m
from base075 import TARGETS, RULES, P, E, check, f, digest, read, stamp, write

VERIFIED = m.DEST / "verified.json"


def verified_tables():
    info = read(m.AUDIT)
    check(info["inputs"] == m.bindings(), "table inputs")
    for file, entry in info["files"].items():
        check(digest(m.DEST / file) == entry["sha256"], file)
    return digest(m.AUDIT)


def table(name):
    return pd.read_csv(m.DEST / name, encoding="utf-8-sig", float_precision="round_trip")


def independent_pca(train, queries):
    # Use the covariance matrix rather than the reference script's thin SVD.
    train_z, query_z = [], []
    for i in range(3):
        x = train[f"x{i}"].astype(float)
        mean = np.mean(x, axis=0)
        x = x - mean
        values, directions = np.linalg.eigh((x.T @ x) / len(x))
        project = directions[:, -32:] / np.maximum(np.sqrt(values[-32:]), 1e-5)
        train_z.append(x @ project)
        query_z.append((queries[f"x{i}"] - mean) @ project)
    return np.column_stack(train_z), np.column_stack(query_z)


def rebuild(train, x, data, z, ids):
    y = train["label"][ids]
    az = train["az"][ids]
    pools = [np.flatnonzero(y == c) for c in range(10)]
    answer = np.empty((len(RULES), len(z)))

    @lru_cache(maxsize=None)
    def local(refs):
        bank = x[ids[list(refs)]]
        centre = bank.mean(0)
        v = bank - centre
        rank = min(3, len(refs) - 1)
        axes = svd(v, lapack_driver="gesvd", full_matrices=False)[2][:rank]
        limit = 2 * np.std(v @ axes.T, axis=0, ddof=1) if rank else np.empty(0)
        return centre, axes, limit

    for j, (point, top, angle) in enumerate(zip(z, data["pred"], data["az"], strict=True)):
        rows = pools[top]
        anchor = (round(float(angle) / 5) * 5) % 360
        dist = np.abs(az[rows] - anchor)
        dist = np.minimum(dist, 360 - dist)
        ordered = rows[np.argsort(dist, kind="stable")]
        for i, rule in enumerate(RULES):
            k = min(32, max(4, int(np.sum(dist <= 20)))) if rule == "D20" else int(rule[1:])
            centre, axes, limit = local(tuple(ordered[:k]))
            projection = np.clip(axes @ (point - centre), -limit, limit)
            residual = point - (centre + projection @ axes)
            answer[i, j] = np.mean(np.square(residual))
    return answer


def audit_features(d, t, values, raw, token):
    verified = {}
    clean = f.get("normal")
    normal = ev.get(t, "normal", token)
    train = b.read_fit(t, "train")
    control = b.read_fit(t, "cal")
    manifest = f.z.manifest(d)
    np.testing.assert_array_equal(normal["ids"], manifest["normal"]["ids"])
    np.testing.assert_array_equal(control["ids"], manifest["cal"]["ids"])
    check(not set(normal["scene"]) & (set(train["scene"]) | set(control["scene"])), "leak")
    fit = cal.get(t)
    np.testing.assert_array_equal(np.sort(fit["scores"], axis=-1)[:, :, 308], fit["limits"])
    tags = ["cal", "normal", *b.groups(t)]
    choices = []
    parts = []
    diagnostics = {}
    for tag in tags:
        if tag == "cal":
            v = control
            score = fit["scores"]
        else:
            v = ev.get(t, tag, token)
            score = values[tag]
            ev.validate(v, tag, normal, clean)
            info = read(b.path(t, tag).with_suffix(".json"))
            if tag == "normal":
                original = raw[v["ids"]]
                check(np.array_equal(v["pred"], d.subset(t, "normal")["pred"][v["ids"]]), "target")
            else:
                src, _, role = tag.rpartition("__")
                src = src or t
                archive = d.subset(src, role)
                pos = {k: i for i, k in enumerate(archive["ids"])}
                rows = np.asarray([pos[k] for k in v["ids"]], dtype=int)
                correct = set(normal["ids"][normal["label"] == normal["pred"]])
                eligible = set(archive["ids"][archive["success"].astype(bool)]) & correct
                excluded = set(info["recovered"])
                check(
                    eligible == set(v["ids"]) | excluded and not excluded.intersection(v["ids"]),
                    "denominator",
                )
                copy = d.cached(src, role, raw)
                original = copy[rows]
                all_rows = np.nonzero(np.isin(archive["ids"], list(eligible)))[0]
                check(f.z.hash_array(copy[all_rows]) == info["candidates"], "candidates")
                check(info["n"] == len(v["ids"]) == score.shape[-1], "number of positives")
                diagnostics[tag] = len(v["ids"])
            check(f.z.hash_array(original) == info["pixels"], "pixels")
            if t == "resnet18" and tag in f.TAGS:
                prev = f.get(tag)
                common, here, prior = np.intersect1d(v["ids"], prev["ids"], return_indices=True)
                verified[tag] = dict(
                    now=len(v["ids"]),
                    old=len(prev["ids"]),
                    shared=len(common),
                    predictions=int(np.count_nonzero(v["pred"][here] != prev["pred"][prior])),
                )
        if len(v["ids"]):
            ix = np.unique(np.linspace(0, len(v["ids"]) - 1, 3, dtype=int))
            choices.append({k: v[k][ix] for k in ("x0", "x1", "x2", "az", "pred")})
            parts.append(score[:, :, ix])
    sample = {k: np.concatenate([v[k] for v in choices]) for k in choices[0]}
    expected = np.concatenate(parts, axis=2)
    x, z = independent_pca(train, sample)
    checked = 0
    maxdiff = 0
    for i, bank in enumerate(b.banks()):
        ids = bank.rows(train["label"])
        current = rebuild(train, x, sample, z, ids)
        np.testing.assert_allclose(current, expected[i], rtol=2e-8, atol=2e-8)
        checked += current.size
        maxdiff = max(maxdiff, float(np.max(abs(current - expected[i]))))
        if bank.n <= 40:
            for arr in values.values():
                np.testing.assert_array_equal(arr[i], np.repeat(arr[i, :1], len(RULES), axis=0))
    return dict(
        examples=checked,
        max_error=maxdiff,
        previous=verified,
        positives=diagnostics,
        normal_errors=int((normal["pred"] != normal["label"]).sum()),
    )


def roc(pos, neg):
    if not len(pos):
        return np.nan, np.nan
    scores = np.concatenate([neg, pos])
    label = np.repeat([0, 1], [len(neg), len(pos)])
    fp, tp, _ = roc_curve(label, scores, drop_intermediate=False)
    return 100 * auc(fp, tp), 100 * tp[fp <= 0.05].max()


def audit_metrics(target, values, token, common, sub):
    detail, means = sub
    total = 0
    for tag in common if common else [k for k in values if k != "normal"]:
        pos = values[tag]
        if common:
            ids = ev.get(target, tag, token)["ids"]
            indices = [int(np.flatnonzero(ids == key)[0]) for key in common[tag]]
            pos = pos[:, :, indices]
        neg = values["normal"]
        numbers = np.empty((len(b.banks()), len(RULES), 2))
        for i, bank in enumerate(b.banks()):
            for j, rule in enumerate(RULES):
                numbers[i, j] = roc(pos[i, j], neg[i, j])
                total += 1
        for j, rule in enumerate(RULES):
            ids = [(target, tag, rule, x.n, x.seed) for x in b.banks()]
            actual = detail.loc[ids]
            np.testing.assert_allclose(
                numbers[:, j], actual[["auc", "tpr"]].values, atol=2e-9, rtol=0, equal_nan=True
            )
            check(actual.positives.eq(pos.shape[-1]).all() and actual.fp.eq(23).all(), "counts")
            np.testing.assert_array_equal(actual.threshold.values, np.sort(neg[:, j], axis=1)[:, 448])
            check(
                np.array_equal(actual.tp, (pos[:, j] > actual.threshold.values[:, None]).sum(1)), "TP count"
            )
            check(
                np.array_equal(actual.fp, (neg[:, j] > actual.threshold.values[:, None]).sum(1)), "FP count"
            )
            for n in P["sizes"]:
                group = numbers[[i for i, x in enumerate(b.banks()) if x.n == n], j]
                entry = means.loc[(target, tag, rule, n)]
                check(
                    entry["成功样本数"] == pos.shape[-1] and entry["参考库重复数"] == len(group), "summary n"
                )
                np.testing.assert_allclose(
                    group.mean(0), [entry[m.AUC], entry[m.TPR]], atol=2e-9, rtol=0, equal_nan=True
                )
    return total


def indexed(detail, mean):
    return (
        table(detail).set_index([*m.DIM, "seed"], verify_integrity=True),
        table(mean).set_index(["target", "tag", "近邻规则", "总张数"], verify_integrity=True),
    )


def main(d):
    reference = verified_tables()
    raw = d.clean("normal")
    token, _ = ev.bind(d, raw)
    header = indexed("detail.csv", m.CSV.name)
    paired = indexed("matched_detail.csv", "同底图_直接攻击.csv")
    common = {
        tag: sorted(set.intersection(*(set(ev.get(t, tag, token)["ids"]) for t in TARGETS)))
        for tag in E["direct"]
    }
    tests = {}
    for t in TARGETS:
        direct = sc.get(t, "direct")
        trans = sc.get(t, "transfer")
        # Keep each original batched score next to its own empirical threshold. The two dot
        # products can differ by an ulp; also verify identical ranked alarms for every split.
        one, two = direct["normal"], trans["normal"]
        np.testing.assert_allclose(one, two, atol=1e-11, rtol=1e-11)
        np.testing.assert_array_equal(
            one > sc.threshold(one)[:, :, None], two > sc.threshold(two)[:, :, None]
        )
        values = {**direct, **{k: v for k, v in trans.items() if k != "normal"}}
        check(list(values) == ["normal", *b.groups(t)], t)
        print(stamp(), t, "inputs and reconstruction", flush=True)
        meta = audit_features(d, t, values, raw, token)
        print(stamp(), t, "ROC", meta["examples"], meta["max_error"], flush=True)
        tests[t] = dict(
            **meta,
            curves=audit_metrics(t, direct, token, None, header)
            + audit_metrics(t, trans, token, None, header),
            normal_batch_difference=float(np.max(abs(one - two))),
            shared_curves=audit_metrics(t, direct, token, common, paired),
        )
    check(reference == verified_tables(), "table change")
    write(
        VERIFIED,
        dict(
            measured=reference,
            audit=digest(b.HERE / "audit075.py"),
            models=tests,
            matched={k: len(v) for k, v in common.items()},
            at=stamp(),
        ),
    )
    print("Verified", digest(VERIFIED), sum(v["curves"] for v in tests.values()), "ROC curves", flush=True)


if __name__ == "__main__":
    source = b.startup()
    with threadpool_limits(1, user_api="blas"):
        main(source)
