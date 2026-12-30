"""按攻击与参考图张数单独统计，不合并不同种子的分数。"""

import argparse
import io

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import score075 as sc
from base075 import OUT, E, P, RULES, TARGETS, check, read, write, digest, f

DEST = OUT / "results"
CSV = DEST / "逐攻击_参考图张数_AUROC_TPR5.csv"
AUDIT = DEST / "measured.json"
DIM = ["target", "tag", "rule", "n"]
AUC = "AUROC(%)"
TPR = "TPR@5% FPR(%)"


def key_names(target, tag):
    src, _, method = tag.rpartition("__")
    fields = method.split("_")
    attack = {"fgsm": "FGSM", "autoattack": "AutoAttack", "pgd": "PGD", "cw": "CW", "deepfool": "DeepFool"}[
        fields[0]
    ]
    return dict(
        目标分类器=TARGETS[target]["name"],
        攻击来源=TARGETS[src]["name"] if src else "直接",
        攻击方法=attack,
        扰动预算=("/".join(fields[1:]) if len(fields) > 1 else "L2"),
    )


def rows(target, tag, pos, neg, selected=None):
    if selected is not None:
        pos = pos[:, :, selected]
    clean_n = neg.shape[2]
    cut = sc.threshold(neg)
    fp = (neg > cut[:, :, None]).sum(axis=2)
    check(clean_n == E["normal"] and (fp <= int(clean_n * E["rate"])).all(), "FPR limit")
    for i, bank in enumerate(b.banks()):
        for j, rule in enumerate(RULES):
            auc, tpr = sc.metrics(pos[i, j], neg[i, j])
            tp = int(np.sum(pos[i, j] > cut[i, j]))
            yield dict(
                target=target,
                tag=tag,
                rule=rule,
                n=bank.n,
                seed=bank.seed,
                positives=pos.shape[2],
                negatives=clean_n,
                fp=int(fp[i, j]),
                tp=tp,
                auc=auc,
                tpr=tpr,
                threshold=cut[i, j],
            )


def metric_pairs(target, part):
    panel = sc.get(target, part)
    neg = panel.pop("normal")
    return panel, neg


def collect():
    main, matched, counts = [], [], []
    token = digest(ev.LOCK)
    check(cal.frozen() == read(ev.LOCK)["freeze"], "freeze")
    common = {}
    for tag in E["direct"]:
        ids = [ev.get(t, tag, token)["ids"] for t in TARGETS]
        common[tag] = sorted(set.intersection(*map(set, ids)))
    for t in TARGETS:
        base = None
        for part in ("direct", "transfer"):
            panel, neg = metric_pairs(t, part)
            if base is None:
                base = neg
            np.testing.assert_allclose(base, neg, atol=1e-11, rtol=1e-11)
            for tag, pos in panel.items():
                meta = read(b.path(t, tag).with_suffix(".json"))
                check(pos.shape[2] == meta["n"], tag)
                counts.append(
                    dict(
                        target=t,
                        tag=tag,
                        available=meta["available"],
                        source=meta["source_success"],
                        eligible=meta["eligible"],
                        success=meta["n"],
                        removed=len(meta["recovered"]),
                    )
                )
                main.extend(rows(t, tag, pos, neg))
                if tag in common:
                    valid = np.isin(ev.get(t, tag, token)["ids"], common[tag])
                    check(valid.sum() == len(common[tag]), tag)
                    matched.extend(rows(t, tag, pos, neg, valid))
        print(t, len(main), "rows", flush=True)
    return pd.DataFrame(main), pd.DataFrame(matched), pd.DataFrame(counts)


def aggregate(df):
    check(not df.duplicated([*DIM, "seed"]).any(), "duplicates")
    check(df.groupby(["target", "tag"]).positives.nunique().eq(1).all(), "different denominator")
    check(df.negatives.eq(E["normal"]).all() and df.fp.eq(int(E["normal"] * E["rate"])).all(), "FP count")
    check(
        df.loc[df.positives > 0, ["auc", "tpr"]].apply(lambda x: x.between(0, 100)).all().all(),
        "metric range",
    )
    result = (
        df.groupby(DIM, sort=False)
        .agg(
            positives=("positives", "first"),
            negatives=("negatives", "first"),
            fp=("fp", "first"),
            repeats=("seed", "size"),
            auc=("auc", "mean"),
            tpr=("tpr", "mean"),
            auc_sd=("auc", "std"),
            tpr_sd=("tpr", "std"),
            auc_min=("auc", "min"),
            auc_max=("auc", "max"),
            tpr_min=("tpr", "min"),
            tpr_max=("tpr", "max"),
        )
        .reset_index()
    )
    check(
        result.repeats.eq(np.where(result.n == P["sizes"][0], 1, len(P["seeds"]))).all(), "incomplete seeds"
    )
    for field in ("auc", "tpr"):
        full = result.loc[result.n == P["sizes"][0], ["target", "tag", "rule", field]].rename(
            columns={field: "ref"}
        )
        result = result.merge(
            full, on=["target", "tag", "rule"], sort=False, how="left", validate="many_to_one"
        )
        result[field + "_diff"] = result[field] - result.pop("ref")
    return result


def publish(frame):
    out = []
    for r in frame.itertuples():
        record = {
            **key_names(r.target, r.tag),
            "近邻规则": r.rule,
            "总张数": r.n,
            AUC: r.auc,
            TPR: r.tpr,
            "AUROC较全库变化(百分点)": r.auc_diff,
            "TPR较全库变化(百分点)": r.tpr_diff,
            "成功样本数": r.positives,
            "正常图数": r.negatives,
            "误报数": r.fp,
            "实际FPR(%)": r.fp * 100 / r.negatives,
            "参考库重复数": r.repeats,
            "AUROC抽样标准差": r.auc_sd,
            "TPR抽样标准差": r.tpr_sd,
            "AUROC最小": r.auc_min,
            "AUROC最大": r.auc_max,
            "TPR最小": r.tpr_min,
            "TPR最大": r.tpr_max,
            "target": r.target,
            "tag": r.tag,
        }
        out.append(record)
    return pd.DataFrame(out)


def r072_difference(official):
    import audit072 as previous

    old = previous.check_reports()["detail"]
    old = old.loc[
        old.family.isin(["nested", "full"])
        & old.gap.eq(0)
        & old.bias.eq(0)
        & old.rule.isin(RULES)
        & old.tag.isin(f.TESTS)
    ].copy()
    old["tpr"] = 100 * old.equal / old.rows
    endpoint = ["rule", "n", "tag"]
    base = (
        old.groupby(endpoint, sort=False)
        .agg(auc=("auc", "mean"), tpr=("tpr", "mean"), positives=("rows", "first"))
        .reset_index()
    )
    both = official.loc[
        official.target.eq("resnet18") & official.tag.isin(f.TESTS), [*endpoint, "auc", "tpr", "positives"]
    ]
    both = both.merge(base, on=endpoint, validate="one_to_one", suffixes=("", "_r072"))
    check(len(both) == len(f.TESTS) * len(P["sizes"]) * len(RULES), "r072 overlap")
    for key in ("auc", "tpr", "positives"):
        both[key + "_delta"] = both[key] - both[key + "_r072"]
    return both


def csv_bytes(frame):
    stream = io.StringIO()
    frame.to_csv(
        stream, index=False, float_format="%.17g" if "threshold" in frame else "%.12g", lineterminator="\n"
    )
    return stream.getvalue().encode("utf-8-sig")


def bindings():
    return dict(
        code=b.signature("measure075.py", "score075.py", "evaluate075.py", "calibrate075.py"),
        freeze=cal.frozen(),
        evaluation=digest(ev.LOCK),
        scores={
            t: {part: digest(sc.filename(t, part).with_suffix(".json")) for part in ("direct", "transfer")}
            for t in TARGETS
        },
    )


def main(verify):
    DEST.mkdir(exist_ok=True, parents=True)
    start = bindings()
    detail, paired, counts = collect()
    report = aggregate(detail)
    matched = aggregate(paired)
    compare = r072_difference(report)
    check(
        len(counts) == sum(len(b.groups(t)) for t in TARGETS)
        and len(detail) == len(counts) * len(RULES) * len(b.banks()),
        "scope",
    )
    check(len(report) == len(counts) * len(RULES) * len(P["sizes"]), "coverage")
    files = {}
    for filename, table in [
        (CSV.name, publish(report)),
        ("detail.csv", detail),
        ("counts.csv", counts),
        ("同底图_直接攻击.csv", publish(matched)),
        ("matched_detail.csv", paired),
        ("r072_difference.csv", compare),
    ]:
        data = csv_bytes(table)
        path = DEST / filename
        if verify:
            check(path.read_bytes() == data, filename)
        else:
            path.write_bytes(data)
        files[filename] = dict(sha256=digest(path), rows=len(table))
    check(start == bindings(), "inputs changed")
    report = dict(inputs=start, files=files)
    if verify:
        check(read(AUDIT) == report, "audit")
    else:
        write(AUDIT, report)
    print("Tables", {k: v["rows"] for k, v in files.items()})
    print(
        "r072 maximum absolute changes",
        compare[["auc_delta", "tpr_delta", "positives_delta"]].abs().max().to_dict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    b.startup()
    with threadpool_limits(1, user_api="blas"):
        main(parser.parse_args().check)
