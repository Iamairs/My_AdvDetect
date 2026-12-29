"""从复核后的逐项计数构建可离线查阅的独立研究报告。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
R = ROOT / P["output"] / "results"
DEST = ROOT / "docs/studies/20261230_学习稳定干预/检测报告.html"
SEED = P["training"]["seed"]
SECOND = P["training"]["repeat_seed"]

BASE = {
    "invariant": "原第六种 · 三方向旋转",
    "invariant_random": "原版 · 随机旋转",
    "invariant_shuffled": "原版 · 旋转错位",
    "old": "原旋转 · 改读有符号均值",
    "old_random": "随机旋转 · 新读法",
    "old_roll": "错位旋转 · 新读法",
    "proj": "条件重采样 × 8",
    "md": "预测类马氏距离",
    "gap": "低置信度（前两名分差）",
    "jpeg": "JPEG 后特征变化",
    "regression": "跨层岭回归",
    "closest": "最近类马氏距离",
    "turn": "等能量转向",
    "turn_random": "随机转向",
    "turn_roll": "错位转向",
    "shrink": "只减半局部细节",
    "mirror": "图像反射",
    "mirror_fixed": "固定中心反射",
    "sensor_center": "加噪训练 · 回填中心",
    "mirror_center": "普通训练 · 回填中心",
    "mirror_fixed_center": "回填固定中点",
    "pixel_center": "像素目标 · 回填中心",
    "pixel": "像素目标反射",
    "hidden": "隐藏特征反射",
    "hidden_fixed": "固定中心特征反射",
    "local": "中间层目标反射",
    "hidden_random": "随机坐标特征反射",
    "paired": "错配训练反射",
    "paired_shift": "错配训练 · 中心错位",
    "ortho": "保持能量的反射",
    "ortho_pixel": "保持能量 · 像素目标",
    "ortho_swap": "保持能量 · 固定互换",
    "ortho_random": "保持能量 · 随机轴",
    "ortho_roll": "保持能量 · 错位轴",
    "sensor": "普通加噪训练的反射",
    "class_state": "只看车型判别坐标",
    "score_state": "只看十类得分",
    "repeated_state": "两种普通观测 · 只看得分",
    "rank": "分位反射",
    "rank_noisy": "分位反射 · 普通加噪",
    "rank_median": "条件中位数反射",
    "sensor_score_change": "加噪训练 · 只看响应（类内距离）",
    "sensor_class_change": "加噪训练 · 只看响应（车型版）",
    "rank_half": "分位移动半圈",
    "sensor_score_joint": "十类得分与反射响应",
    "sensor_class_joint": "车型判别坐标与反射响应",
    "sensor_score_independent": "十类得分与响应 · 独立相加",
    "sensor_class_independent": "车型坐标与响应 · 独立相加",
    "sensor_repeated": "两种普通观测联合拟合",
    "sensor_profile": "扣除普通噪声方向",
}
SUFFIX = {
    "joint": "联合距离",
    "independent": "独立相加",
    "residual": "条件残差",
    "change": "仅看响应",
    "cov": "响应协方差校正",
    "move": "只读改动量",
    "symmetry": "端点差异占比",
    "map": "读激活后完整图",
    "spread": "互补差",
    "drop": "距离下降量",
    "oriented": "标准化方向",
    "radial": "全局中心方向",
    "profile": "扣除噪声方向",
    "pooled": "共用协方差",
}
SHORT = {"sensor": "加噪训练", "pixel": "像素目标", "mirror_fixed": "固定中心", "mirror": "原反射"}
LABELS = {
    "cal": "15° 校准",
    "cal17": "17° 校准",
    "normal": "普通图",
    "external": "未见车辆",
    "noise_8": "均匀噪声 ±8/255",
    "gaussian4": "高斯噪声 σ=4/255",
    "brightness": "亮度提高 5%",
    "speckle": "乘性噪声 σ=0.1",
    "mistakes": "普通图 · 自然错分",
    "correct": "普通图 · 分类正确",
    "unseen_correct": "未见车 · 分类正确",
    "unseen_wrong": "未见车 · 自然错分",
    "cw": "CW",
    "deepfool": "DeepFool",
}
for strength in (4, 8):
    for tag, name in [("fgsm", "FGSM"), ("pgd", "PGD"), ("autoattack", "AutoAttack")]:
        LABELS[f"{tag}_{strength}_255"] = f"{name} {strength}/255"


def label(k):
    if k in BASE:
        return BASE[k]
    for tag, word in [("_score_", "十类得分"), ("_class_", "车型坐标"), ("_repeated", "两种观测")]:
        if tag in k:
            a, z = k.split(tag)
            return " · ".join([SHORT.get(a, BASE[a]), word, SUFFIX[z.lstrip("_") or "joint"]])
    first, end = k.rsplit("_", 1)
    return BASE[first] + " · " + ("互补分组" if end == "joint" else SUFFIX[end])


def table(name):
    return pd.read_csv(R / (name + ".csv"), encoding="utf-8", float_precision="round_trip")


def extract():
    d = pd.concat([table("all_detail"), table("centre_detail"), table("symmetry_detail")], ignore_index=True)
    assert not d.duplicated(["seed", "method", "rule", "group"]).any()
    assert d.k.between(0, d.n).all() and np.allclose(d.k / d.n, d.rate)
    methods = d.method.unique().tolist()
    groups = d.group.unique().tolist()
    repeated = d[d.seed == SECOND].group.unique().tolist()
    names = {m: label(m) for m in methods}
    assert len(set(names.values())) == len(names)
    n = d.groupby("group").n.first().to_dict()
    assert d.groupby("group").n.nunique().max() == 1
    rows = {}
    for seed, sub in [(SEED, groups), (SECOND, repeated)]:
        keys = "main" if seed == SEED else "repeat"
        block = d[d.seed == seed]
        data = {}
        for m, part in block.groupby("method", sort=False):
            q = part[part.rule == "fixed"].set_index("group").loc[sub]
            au = [round(t * 100, 8) if np.isfinite(t) else None for t in q.auroc]
            data[m] = {"auc": au, "rule": {}}
            if seed == SEED:
                data[m]["wrong"] = [round(t * 100, 8) if np.isfinite(t) else None for t in q.auc_mistake]
            rules = {"fixed", "strict", "source", "source_strict", "same_fp", "same_fp1"}
            if seed == SEED:
                rules.update(["guard", "all5"])
            if "repeated" in m:
                rules.update(["mixed_fixed", "mixed_source", "mixed_strict", "mixed_source_strict"])
            assert set(part.rule) == rules and len(part) == len(sub) * len(rules)
            for mode, v in part.groupby("rule", sort=False):
                h = v.set_index("group").loc[sub]
                assert h.threshold.nunique() == 1
                data[m]["rule"][mode] = [float(h.threshold.iloc[0]), *[int(k) for k in h.k]]
        rows[keys] = data
    storage = {}
    store = pd.concat([table("storage"), table("centre_storage"), table("symmetry_storage")], ignore_index=True)
    assert len(store) == 3 * len(methods) and set(store.method) == set(methods)
    for k, u in store.groupby("method", sort=False):
        storage[k] = {q.group: [int(q.before), int(q.original_hit), int(q.rounded_hit)] for q in u.itertuples()}

    def subset(name, columns, **sel):
        v = table(name)
        for k, allowed in sel.items():
            v = v[v[k].isin(allowed)]
        return v[columns].round(8).to_dict(orient="records")

    off = ["sensor_score_joint", "sensor", "mirror", "sensor_class_joint", "rank"]
    col = ["method", "rule", "group"]
    diagnosis = subset(
        "unchanged", col + ["n", "alarm", "wrong", "hit_wrong", "same", "hit_same"], method=off, rule=["fixed"]
    )
    matched = subset(
        "matched_noise",
        col + ["n", "clean", "adv", "noise", "only_adv", "only_noise", "above"],
        method=off,
        rule=["fixed"],
    )
    unc = subset(
        "cal_sensitivity",
        col + ["point", "lo", "hi"],
        group=["direct8", "vgg19", "vit_tiny_patch16", "normal", "external", "noise_8"],
    )
    errors = table("wrong_controls")
    mask = d[(d.seed == SEED) & (d.rule == "fixed")][["method", "group", "auc_mistake"]]
    m = errors[errors.reference == "normal"].merge(mask, on=["method", "group"], validate="1:1")
    assert len(m) * 2 == len(errors) and np.allclose(m.mean_auc, m.auc_mistake)
    errors = errors.round(8).astype(object).where(errors.notna(), None).to_dict(orient="records")
    physics = subset(
        "diagnosis",
        ["group", "pixel_rms", "in_axis", "motion_rms", "margin", "response", "toward_clean", "relative"],
        method=["mirror"],
        group=[tag for tag in groups if tag not in ("normal", "external")],
    )
    timing = json.loads((R / "latency.json").read_text(encoding="utf-8"))
    assert set(timing["parameters"].values()) == {22977}
    audit = json.loads((R / "numeric_audit.json").read_text(encoding="utf-8"))
    extra = json.loads((R / "centre_audit.json").read_text(encoding="utf-8"))
    sym = json.loads((R / "symmetry_audit.json").read_text(encoding="utf-8"))
    checksums = {
        **audit["files"],
        **{"centre_" + k + ".csv": v for k, v in extra["files"].items()},
        **{"symmetry_" + k + ".csv": v for k, v in sym["files"].items()},
    }
    for name, sha in checksums.items():
        assert hashlib.sha256((R / name).read_bytes()).hexdigest() == sha, name
    assert sum(v["counts"] for a in (audit, extra, sym) for v in a["data"].values()) == len(d)
    centregroups = ["direct8", "vgg19", "vit_tiny_patch16", "normal", "external", "noise_8"]
    centres = subset(
        "centre_paired", col + ["reflection", "centre", "advantage", "lo", "hi"], group=centregroups
    )
    alarms = table("false_alarms")
    counts = d[(d.seed == SEED) & (d.rule == "fixed")][["method", "group", "n", "k"]]
    checked = alarms[alarms.subset == "all"].merge(counts, on=["method", "group"], validate="1:1")
    assert (checked.n_x == checked.n_y).all() and (checked.alarms == checked.k).all()
    assert len(checked) == (alarms.subset == "all").sum()
    alarms = alarms[alarms.subset != "serial"].astype(object)
    alarms = alarms.where(alarms.notna(), None).to_dict(orient="records")
    replay = table("replay")
    second = table("centre_replay")
    assert (second["readouts"] == 12).all() and (replay["scores"] == 173).all()
    assert second.set_index(["seed", "group"]).single.equals(replay.set_index(["seed", "group"]).rechecked)
    assert len(methods) == 185 and len(replay) == 37 and replay.n_single.sum() == 148
    checks = dict(
        n=len(d),
        au=sum(v["auroc"] for a in (audit, extra, sym) for v in a["data"].values()),
        images=int(replay.rechecked.sum()),
        individual=int(replay.n_single.sum()),
    )
    return dict(
        **rows,
        n=n,
        names=names,
        groups=groups,
        repeatGroups=repeated,
        labels=LABELS,
        storage=storage,
        diagnosis=diagnosis,
        matched=matched,
        unc=unc,
        checks=checks,
        physics=physics,
        errors=errors,
        time=timing["milliseconds"],
        centre=centres,
        alarms=alarms,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    template = (HERE / "report.html.in").read_text(encoding="utf-8")
    assert template.count("/*__PAYLOAD__*/") == 1
    data = extract()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    out = template.replace("/*__PAYLOAD__*/", payload)
    if args.check:
        if DEST.read_text(encoding="utf-8") != out:
            raise ValueError("报告文件与已复核的汇总不一致")
    else:
        DEST.parent.mkdir(exist_ok=True, parents=True)
        DEST.write_text(out, encoding="utf-8", newline="\n")
    print(DEST.relative_to(ROOT), len(data["names"]), len(out.encode("utf-8")))


if __name__ == "__main__":
    main()
