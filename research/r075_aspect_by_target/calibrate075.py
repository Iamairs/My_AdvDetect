"""各目标用 2,334 张正常图拟合三个 PCA。先锁定参考索引、规则与独立校准分数。"""

import numpy as np
from threadpoolctl import threadpool_limits

import base075 as b
from base075 import f, s, digest, read, write, stamp, check, E, OUT, TARGETS, RULES, FROZEN


def archive(target):
    return OUT / "calibration" / (target + ".npz")


def load_pca(values):
    return [tuple(values[field + str(i)] for field in ("mean", "basis", "std")) for i in range(3)]


def subsets(labels):
    indexes = {}
    last = {}
    reference = read(s.FROZEN)["config"]
    for bank in b.banks():
        rows = bank.rows(labels)
        check(f.z.hash_array(rows) == reference[bank.key]["rows"], "different from r072")
        if bank.seed:
            check(np.isin(rows, last.get(bank.seed, indexes[b.banks()[0].key])).all(), "not nested")
            last[bank.seed] = rows
        indexes[bank.key] = rows
    return indexes


def score(train, projected, ids, query, pred, angle):
    det = s.Gallery(projected[ids], train["label"][ids], train["az"][ids], query, pred, angle, ids)
    # Several rules share the same reference sets when the gallery is small.
    results = []
    for rule in RULES.values():
        out = np.full(len(query), np.nan)
        for rows, refs in det.groups(rule):
            check(len(refs) > 0 and (det.labels[refs] == pred[rows[0]]).all(), "references")
            geometry = det.geom(np.sort(refs).astype(np.int32).tobytes())
            out[rows] = s.residual(query[rows], geometry)
        check(np.isfinite(out).all() and out.min() >= 0, "scores")
        results.append(out)
    det.geom.cache_clear()
    return np.stack(results)


def bind():
    return dict(code=b.signature("calibrate075.py"), normal=b.verify_normal())


def frozen():
    lock = read(FROZEN)
    check(lock["fit"] == bind() and list(lock["files"]) == list(TARGETS), "normal freeze")
    for t, sha in lock["files"].items():
        file = archive(t)
        check(
            digest(file.with_suffix(".json")) == sha
            and read(file.with_suffix(".json"))["sha256"] == digest(file),
            t,
        )
    return digest(FROZEN)


def get(target):
    return f.unpack(archive(target), dict(target=target, fit=read(FROZEN)["fit"]))


def calibrate():
    if FROZEN.exists():
        print("Frozen", frozen())
        return
    info = bind()
    indices = None
    files = {}
    for t in TARGETS:
        train, cal = [b.read_fit(t, k) for k in ("train", "cal")]
        check(set(train["scene"]).isdisjoint(cal["scene"]), "leakage")
        idx = subsets(train["label"])
        common = {k: f.z.hash_array(v) for k, v in idx.items()}
        if indices is None:
            indices = common
        check(indices == common, "different reference sets")
        file = archive(t)
        identity = dict(target=t, fit=info)
        if not file.with_suffix(".json").exists():
            pca = s.fit_pca(f.blocks(train))
            x = f.project(f.blocks(train), pca)
            z = f.project(f.blocks(cal), pca)
            check(x.shape == (2334, 96) and z.shape == (E["cal"], 96), "embedding")
            summary = {
                name + str(i): v
                for i, group in enumerate(pca)
                for name, v in zip(("mean", "basis", "std"), group, strict=True)
            }
            summary["train"] = x
            summary["cal"] = z
            scores = []
            for j, ids in enumerate(idx.values()):
                scores.append(score(train, x, ids, z, cal["pred"], cal["az"]))
                if j % 20 == 0:
                    print(stamp(), t, j + 1, len(idx), flush=True)
            summary["scores"] = np.stack(scores)
            summary["limits"] = np.array([[s.l.cutoff(v, E["rate"]) for v in row] for row in scores])
            f.pack(file, summary, identity)
        fit = f.unpack(file, identity)
        check(fit["scores"].shape == (len(idx), len(RULES), len(cal["pred"])), "calibration shape")
        count = (fit["scores"] > fit["limits"][:, :, None]).sum(2)
        check(np.all(count <= len(cal["pred"]) * E["rate"]), "calibration")
        files[t] = digest(file.with_suffix(".json"))
        print(stamp(), t, "calibration FP", count.min(), count.max(), flush=True)
    check(info == bind(), "fit changed")
    write(FROZEN, dict(fit=info, files=files, banks=indices, rules=list(RULES), at=stamp()))
    print("Frozen", frozen(), len(indices) * len(RULES) * len(TARGETS), "cutoffs", flush=True)


if __name__ == "__main__":
    b.startup()
    with threadpool_limits(1, user_api="blas"):
        calibrate()
