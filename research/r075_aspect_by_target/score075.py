"""固定索引与目标的查询特征，按每个库、规则打分。分别存直接和迁移条件以便复核。"""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

import base075 as b
import calibrate075 as cal
import evaluate075 as ev
from base075 import f, TARGETS, RULES, OUT, E, read, check, digest, stamp


def filename(target, part):
    return OUT / "scores" / target / (part + ".npz")


def expected(target, part):
    token = digest(ev.LOCK)
    check(read(ev.LOCK)["code"] == b.signature("evaluate075.py"), "input code")
    check(read(ev.LOCK)["freeze"] == digest(b.FROZEN), "calibration")
    return dict(
        target=target,
        part=part,
        panel=ev.complete(target, part, token),
        inputs=token,
        code=b.signature("score075.py"),
        tags=ev.listed(target, part),
    )


def panel(meta):
    rows = [ev.get(meta["target"], tag, meta["inputs"]) for tag in meta["tags"]]
    return {k: np.concatenate([v[k] for v in rows]) for k in ["x0", "x1", "x2", "pred", "az", "ids"]}, [
        len(v["ids"]) for v in rows
    ]


def get(target, part):
    meta = expected(target, part)
    result = f.unpack(filename(target, part), meta)
    scores = result["scores"]
    lengths = result["lengths"]
    check(len(lengths) == len(meta["tags"]) and lengths[0] == E["normal"], "counts")
    check(
        scores.shape == (len(b.banks()), len(RULES), sum(lengths)) and np.isfinite(scores).all(), "dimensions"
    )
    return dict(zip(meta["tags"], np.split(scores, np.cumsum(lengths)[:-1], axis=2), strict=True))


def threshold(clean):
    return np.sort(clean, axis=-1)[..., -1 - int(E["rate"] * clean.shape[-1])]


def metrics(pos, neg):
    # AUROC counts one for a strictly larger score and half for a tie.
    if len(pos) == 0:
        return np.nan, np.nan
    sorted_neg = np.sort(neg)
    left = np.searchsorted(sorted_neg, pos, side="left")
    right = np.searchsorted(sorted_neg, pos, side="right")
    area = 50.0 * float((left + right).sum()) / (len(pos) * len(neg))
    sensitivity = 100 * int(np.count_nonzero(pos > threshold(neg))) / len(pos)
    return area, sensitivity


def compute(target, part):
    dest = filename(target, part)
    meta = expected(target, part)
    if not dest.with_suffix(".json").exists():
        train = b.read_fit(target, "train")
        idx = cal.subsets(train["label"])
        check(read(b.FROZEN)["banks"] == {k: f.z.hash_array(v) for k, v in idx.items()}, "gallery change")
        fit = cal.get(target)
        source, lengths = panel(meta)
        query = f.project(f.blocks(source), cal.load_pca(fit))
        data = []
        for j, ids in enumerate(idx.values()):
            values = cal.score(train, fit["train"], ids, query, source["pred"], source["az"])
            data.append(values)
            if j % 20 == 0:
                print(stamp(), target, part, j + 1, len(idx), flush=True)
        check(meta == expected(target, part), "inputs changed")
        f.pack(dest, dict(lengths=np.array(lengths), scores=np.stack(data)), meta)
    scores = get(target, part)
    clean = scores.pop("normal")
    # Show the full curve in the final tables. The console includes the same four checkpoints for all attacks.
    print(stamp(), target, part, "n | 2334 512 160 10 (AUROC / TPR5)")
    for tag, values in scores.items():
        means = []
        for n in [2334, 512, 160, 10]:
            pairs = [metrics(values[i, 0], clean[i, 0]) for i, bank in enumerate(b.banks()) if bank.n == n]
            means.append("%.2f/%.2f" % tuple(np.mean(pairs, 0)))
        print(tag, values.shape[-1], *means, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    parser.add_argument("--parts", nargs="+", choices=["direct", "transfer"], default=["direct", "transfer"])
    args = parser.parse_args()
    b.startup()
    cal.frozen()
    with threadpool_limits(1, user_api="blas"):
        for part in args.parts:
            for t in args.targets:
                compute(t, part)
