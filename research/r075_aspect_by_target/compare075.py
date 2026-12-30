"""只做离线解释。汇总真实能用的邻图数量和方位跨度，在四模型共同判对的普通图上配对复核。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import audit075 as a
import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import measure075 as m
import score075 as sc
from base075 import TARGETS, E, RULES, check, s, digest, read, write

DEST = b.OUT / "comparison"


def coverage(t, token, score):
    normal = ev.get(t, "normal", token)
    train = b.read_fit(t, "train")
    angle = normal["az"]
    wrong = normal["label"] != normal["pred"]
    rows = []
    for i, bank in enumerate(b.banks()):
        ids = bank.rows(train["label"])
        az = train["az"][ids]
        labels = train["label"][ids]
        grid = s.l.bins(angle) * s.GRID
        bins = s.circular(grid[:, None], az[None, :])
        diff = s.exact_delta(angle[:, None], az[None, :])
        bins[labels[None, :] != normal["pred"][:, None]] = np.inf
        order = np.argsort(bins, axis=1, kind="stable")[:, : s.A["max"]]
        span = np.take_along_axis(diff, order, axis=1)
        possible = np.isfinite(bins).sum(axis=1)
        close = (bins <= s.MAIN).sum(axis=1)
        for j, (key, rule) in enumerate(RULES.items()):
            nominal = rule.arg if rule.kind == "nearest" else np.clip(close, s.A["min"], s.A["max"])
            n = np.minimum(possible, nominal)
            use = np.arange(span.shape[1]) < n[:, None]
            far = np.where(use, span, -1).max(1)
            cut = sc.threshold(score[i, j])
            rows.append(
                dict(
                    target=t,
                    rule=key,
                    n=bank.n,
                    seed=bank.seed,
                    k=n.mean(),
                    near=np.median(np.where(use, span, np.inf).min(1)),
                    far=np.median(far),
                    outside20_actual=100 * np.mean(far > s.MAIN),
                    outside20_grid=100 * np.mean(n > close),
                    threshold=cut,
                    mistaken_fp=int((wrong & (score[i, j] > cut)).sum()),
                    natural_errors=int(wrong.sum()),
                )
            )
    return pd.DataFrame(rows)


def main():
    basis = cal.frozen()
    token = digest(ev.LOCK)
    check(read(ev.LOCK)["freeze"] == basis, "freeze")
    correct = {}
    for t in TARGETS:
        base = ev.get(t, "normal", token)
        correct[t] = set(base["ids"][base["pred"] == base["label"]])
    normal_ids = sorted(set.intersection(*correct.values()))
    shared = {
        tag: sorted(set.intersection(*(set(ev.get(t, tag, token)["ids"]) for t in TARGETS)))
        for tag in E["direct"]
    }
    groups = []
    reports = []
    files = {}
    for t in TARGETS:
        values = sc.get(t, "direct")
        control = values.pop("normal")
        files[t] = digest(sc.filename(t, "direct"))
        groups.append(coverage(t, token, control))
        matched = control[:, 0, np.isin(ev.get(t, "normal", token)["ids"], normal_ids)]
        for tag, scores in values.items():
            subset = np.isin(ev.get(t, tag, token)["ids"], shared[tag])
            pairs = scores[:, 0, subset]
            check(len(shared[tag]) == pairs.shape[1], "common positive count")
            observations = []
            for pos, neg in zip(pairs, matched, strict=True):
                roc = a.roc(pos, neg)
                np.testing.assert_allclose(roc, sc.metrics(pos, neg), atol=1e-10, rtol=0)
                observations.append(roc)
            for n in b.P["sizes"]:
                rows = np.array(
                    [obs for bank, obs in zip(b.banks(), observations, strict=True) if bank.n == n]
                )
                auc, tpr = rows.mean(0)
                reports.append(
                    dict(
                        target=t,
                        tag=tag,
                        n=n,
                        positive=pairs.shape[1],
                        normal=len(normal_ids),
                        fp=int(len(normal_ids) * E["rate"]),
                        auc=auc,
                        tpr=tpr,
                        repeats=len(rows),
                    )
                )
        print(t, "common correct", matched.shape[1], flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    grid = pd.concat(groups, ignore_index=True)
    stats = grid.drop(columns=["seed"]).groupby(["target", "rule", "n"], sort=False).mean().reset_index()
    check((stats.loc[(stats.rule == "K32") & (stats.n >= 320), "k"] == 32).all(), "32 neighbors")
    out = {}
    for name, df in [
        ("all_correct.csv", pd.DataFrame(reports)),
        ("coverage.csv", stats),
        ("coverage_detail.csv", grid),
    ]:
        path = DEST / name
        path.write_bytes(m.csv_bytes(df))
        out[name] = digest(path)
    write(
        DEST / "verified.json",
        dict(
            code=b.signature("compare075.py", "audit075.py", "measure075.py"),
            inputs=token,
            scores=files,
            outputs=out,
            shared_negative=len(normal_ids),
            shared_positive={tag: len(x) for tag, x in shared.items()},
        ),
    )
    print(
        stats[(stats.rule.isin(["K32", "D20", "K4"])) & stats.n.isin([2334, 512])]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    b.startup()
    with threadpool_limits(1, user_api="blas"):
        main()
