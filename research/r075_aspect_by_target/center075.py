"""解释已有结果。对比全局中心距离、随机同类参考与按方位检索，不更新原模型或阈值。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import audit075 as audit
import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import measure075 as m
import score075 as sc
from base075 import E, TARGETS, RULES, check, digest, f, read, write

OUT = b.OUT / "explanation"
NAME = "全局中心与方位近邻.csv"


def features(t, tag, token, pca):
    obs = ev.get(t, tag, token)
    z = f.project(f.blocks(obs), pca)
    # The frozen PCA subtracts the pooled training mean before per-component scaling.
    return z, obs["pred"], (z * z).mean(1)


def main():
    source = audit.verified_tables()
    check(read(audit.VERIFIED)["measured"] == source, "unverified source")
    token = digest(ev.LOCK)
    check(read(ev.LOCK)["freeze"] == cal.frozen(), "frozen references")
    baseline = audit.table(m.CSV.name).set_index(
        ["target", "tag", "近邻规则", "总张数"], verify_integrity=True
    )
    k = RULES["K8"].arg
    full = b.P["sizes"][0]
    labels = {"全局中心": None, "随机同类1张": b.s.NCLASS, "随机同类8张": k * b.s.NCLASS, "最近8张": full}
    records = []
    for t in TARGETS:
        fit = cal.get(t)
        train = b.read_fit(t, "train")
        pca = cal.load_pca(fit)
        np.testing.assert_allclose(fit["train"].mean(0), 0, atol=1e-10)
        banks = b.banks()
        single = {}
        for i, bank in enumerate(banks):
            if bank.n not in (b.s.NCLASS, k * b.s.NCLASS):
                continue
            ids = bank.rows(train["label"])
            y = train["label"][ids]
            check(np.all(np.bincount(y) == bank.n // b.s.NCLASS), "balanced bank")
            if bank.n == b.s.NCLASS:
                single[i] = fit["train"][ids[np.argsort(y)]]
        check(len(single) == len(b.P["seeds"]), "singletons")
        _, _, clean = features(t, "normal", token, pca)
        limit = sc.threshold(clean)
        check((clean > limit).sum() == int(E["normal"] * E["rate"]), "normal ROC")
        for part in ("direct", "transfer"):
            values = sc.get(t, part)
            for tag, scores in values.items():
                z, pred, norm = features(t, tag, token, pca)
                for i, ref in single.items():
                    # All reference rules collapse to the squared distance to one image.
                    d = ((z - ref[pred]) ** 2).mean(1)
                    np.testing.assert_allclose(
                        scores[i], np.broadcast_to(d, scores[i].shape), rtol=1e-11, atol=1e-11
                    )
                if tag == "normal":
                    continue
                auc, tpr = audit.roc(norm, clean)
                np.testing.assert_allclose([auc, tpr], sc.metrics(norm, clean), rtol=0, atol=1e-10)
                row = {
                    **m.key_names(t, tag),
                    "成功样本数": len(norm),
                    "正常图数": len(clean),
                    "正常图距离中位数": float(np.median(clean)),
                    "成功样本距离中位数": float(np.median(norm)),
                    "正常图经验阈值": float(limit),
                    "target": t,
                    "tag": tag,
                }
                for title, n in labels.items():
                    if n is None:
                        pair = auc, tpr
                    else:
                        old = baseline.loc[(t, tag, "K8", n)]
                        check(old["成功样本数"] == len(norm), "denominator")
                        pair = old[m.AUC], old[m.TPR]
                    row[title + " " + m.AUC], row[title + " " + m.TPR] = pair
                records.append(row)
        print(t, len(records), "conditions verified", flush=True)
    result = pd.DataFrame(records)
    check(len(result) == sum(len(b.groups(t)) for t in TARGETS), "scope")
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / NAME).write_bytes(m.csv_bytes(result))
    write(
        OUT / "verified.json",
        dict(
            source=source,
            inputs=token,
            code=b.signature("center075.py", "audit075.py"),
            rows=len(result),
            table=digest(OUT / NAME),
            at=b.stamp(),
        ),
    )
    print(OUT / NAME, flush=True)


if __name__ == "__main__":
    b.startup()
    with threadpool_limits(1, user_api="blas"):
        main()
