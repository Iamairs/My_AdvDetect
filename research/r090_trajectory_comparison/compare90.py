"""从锁定的历史分数逐项重算，只做离线比较。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
M = P["methods"]
GROUPS = {source: dict(zip(P["attacks"], sizes)) for source, sizes in P["sources"].items()}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(ok, name):
    if not ok:
        raise ValueError(name)


def group_id(source, attack):
    return attack if source == "resnet18" else f"{source}__{attack}"


def load():
    sizes = {"normal": P["normal"], "external": P["unseen"]}
    sizes.update({group_id(s, a): n for s, group in GROUPS.items() for a, n in group.items()})
    ids, scores, cuts, original, summaries = {}, {}, {}, {}, {}
    for run, directory in P["runs"].items():
        folder = ROOT / directory
        lock = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
        archive = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        info = archive["groups"]
        binding = archive.get("link", archive)
        expected = binding.get("lock", binding.get("fit_lock"))
        check(hashlib.sha256((folder / "lock.json").read_bytes()).hexdigest() == expected, run)
        names = lock.get("spec", lock)["methods"]
        keys = {k: names.index(col) for k, (_, r, col) in M.items() if r == run}
        original[run] = {(x["method"], x["source"], x["attack"]): x
                         for x in read(folder / "metrics.csv")}
        summaries[run] = {(x["method"], x["source"], x["conditions"]): x
                          for x in read(folder / "summary.csv")}
        local = (folder / "cal17.npz").exists()
        with np.load(folder / ("cal17.npz" if local else "source.npz")) as z:
            cal = z["values" if local else "cal17_values"]
            check(cal.shape == (P["calibration"], len(names)), run)
            for k, j in keys.items():
                cut = float(np.sort(cal[:, j])[P["rank"] - 1])
                check(cut == lock["cuts"][j], f"{run} {k} 校准阈值")
                check((cal[:, j] > cut).sum() == len(cal) - P["rank"], f"{run} {k} 校准误报")
                cuts[k], scores[k] = cut, {}
        for group, n in sizes.items():
            path = folder / "scores" / f"{group}.npz"
            check(hashlib.sha256(path.read_bytes()).hexdigest() == info[group]["sha"], path)
            with np.load(path) as z:
                identity = {name: z[name] for name in ("ids", "scene", "label", "pred")}
                ref = ids.setdefault(group, identity)
                check(all(np.array_equal(x, ref[name]) for name, x in identity.items()), path)
                values = z["values"]
                check(len(np.unique(ref["ids"])) == n and values.shape == (n, len(names)), path)
                for k, j in keys.items():
                    scores[k][group] = values[:, j].astype(float)
                    check(np.isfinite(scores[k][group]).all(), path)

    normal = ids["normal"]
    errors = normal["label"] != normal["pred"]
    check(errors.sum() == P["natural_errors"], "自然错分数量")
    correct = {i: (c, s) for i, c, s, e in zip(normal["ids"], normal["label"],
                                                normal["scene"], errors) if not e}
    for key, row in ids.items():
        if key in ("normal", "external"):
            continue
        check(np.all(row["label"] != row["pred"]), key)
        check(all(correct.get(i) == (c, s) for i, c, s in zip(
            row["ids"], row["label"], row["scene"])), key)
    print(f"{len(sizes)} 组，{sum(sizes.values())} 张次，{len(P['runs'])} 份分数档案逐行对齐")
    return scores, cuts, errors, original, summaries, ids


def auc(clean, adv):
    clean = np.sort(clean)
    left = np.searchsorted(clean, adv, side="left")
    right = np.searchsorted(clean, adv, side="right")
    return float((left + right).mean() / (2 * len(clean)))


def verify(row, archived):
    for key in row.keys() & archived.keys():
        if key in {"cut5", "fixed_cut"}:
            # 部分旧 CSV 将 float32 阈值序列化为短十进制文本。
            np.testing.assert_allclose(row[key], float(archived[key]), rtol=1e-7, atol=0)
        elif key not in {"method", "source", "attack", "conditions", "name", "run"}:
            np.testing.assert_allclose(row[key], float(archived[key]), rtol=0, atol=1e-12,
                                       err_msg=f"{row['method']} {key}")


def compare():
    scores, cuts, errors, original, summaries, ids = load()
    all_rows, summary, hits = [], [], {}
    cap = int(P["normal"] * P["max_fpr"])
    for k, (name, run, method) in M.items():
        data, cut = scores[k], cuts[k]
        clean = data["normal"]
        test = np.sort(clean)[-cap - 1]
        hits[k] = {g: x > test for g, x in data.items()}
        check(hits[k]["normal"].sum() == cap, k)
        fixed = clean > cut
        base = dict(name=name, run=run, method=method)
        for source, group in GROUPS.items():
            rows = []
            for attack, n in group.items():
                g = group_id(source, attack)
                x, h = data[g], hits[k][g]
                row = dict(**base, source=source, attack=attack, n=n, n_normal=len(clean),
                           auroc=auc(clean, x), tpr5=h.mean(), tp5=h.sum(), fp5=cap, cut5=test,
                           fixed_fpr=fixed.mean(), fixed_fp=fixed.sum(), fixed_tpr=(x > cut).mean(),
                           fixed_tp=(x > cut).sum(), fixed_cut=cut, auc_vs_natural=auc(clean[errors], x))
                verify(row, original[run][method, source, attack])
                rows.append(row)
            all_rows.extend(rows)
            panels = {"six": rows[:6]}
            if source == "resnet18":
                panels["eight"] = rows
            for panel, part in panels.items():
                row = dict(**base, source=source, conditions=panel, count=len(part),
                           n=sum(r["n"] for r in part), fixed_fpr=fixed.mean(),
                           natural_fp=fixed[errors].sum(), external_fpr=(data["external"] > cut).mean())
                for key in ("auroc", "tpr5", "fixed_tpr", "auc_vs_natural"):
                    row[key] = np.mean([r[key] for r in part])
                verify(row, summaries[run][method, source, panel])
                summary.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    write("逐项结果.csv", all_rows)
    write("汇总.csv", summary)
    print(f"{len(all_rows)} 项指标与 {len(summary)} 行摘要复核通过")
    intervals(scores, ids, summary)
    return hits, summary


def overlap(hits):
    # 每种方法先单独控制误报。重叠计数只描述样本，不对应联合检测工作点。
    rows = []
    for g in hits["pc"]:
        if g == "external":
            continue
        a, b, c = [hits[k][g] for k in P["originals"]]
        md = hits["md"][g]
        rows.append(dict(group=g, n=len(a), only_1=(a & ~b & ~c).sum(),
                         only_2=(b & ~a & ~c).sum(), only_3=(c & ~a & ~b).sum(),
                         all_three=(a & b & c).sum(), none=(~(a | b | c)).sum(),
                         md_alone=(md & ~(a | b | c)).sum(), md_miss=(~md).sum(),
                         md_miss_1=(~md & a).sum(), md_miss_2=(~md & b).sum(),
                         md_miss_3=(~md & c).sum(), md_miss_any=(~md & (a | b | c)).sum()))
    write("同图检出重叠.csv", rows)


def intervals(scores, ids, summary):
    """同一场景内共用抽样次数。每次重抽重新确定测试 ROC 的 5% 工作点。"""
    cfg = P["bootstrap"]
    scenes = np.unique(ids["normal"]["scene"])
    size = len(scenes)
    draws = np.random.default_rng(cfg["seed"]).multinomial(
        size, np.full(size, 1 / size), size=cfg["repeats"])
    weights = {}
    for g, row in ids.items():
        if g == "external":
            continue
        idx = np.searchsorted(scenes, row["scene"])
        np.testing.assert_array_equal(scenes[idx], row["scene"])
        weights[g] = draws[:, idx].astype(np.int16)
    mass = {g: w.sum(1) for g, w in weights.items()}
    check(all((n > 0).all() for n in mass.values()), "重抽后空组")
    rank = mass["normal"] - np.floor(mass["normal"] * P["max_fpr"]).astype(int)
    panels = {("resnet18", "eight"): P["attacks"]}
    panels.update({(s, "six"): P["attacks"][:6] for s in GROUPS})
    obs = {(r["name"], r["source"], r["conditions"]): r["tpr5"] for r in summary}
    boots = {}
    for k in dict.fromkeys(key for pair in cfg["contrasts"] for key in pair):
        clean = scores[k]["normal"]
        order = np.argsort(clean)
        cumulative = weights["normal"][:, order].cumsum(1, dtype=np.int32)
        cut = clean[order[(cumulative < rank[:, None]).sum(1)]]
        tp = {g: ((x > cut[:, None]) * weights[g]).sum(1) / mass[g]
              for g, x in scores[k].items() if g not in ("normal", "external")}
        for (s, p), attacks in panels.items():
            boots[k, s, p] = np.mean([tp[group_id(s, a)] for a in attacks], axis=0)
    rows = []
    for a, b in cfg["contrasts"]:
        for s, panel in panels:
            delta = obs[M[a][0], s, panel] - obs[M[b][0], s, panel]
            lo, hi = np.percentile(boots[a, s, panel] - boots[b, s, panel], [2.5, 97.5])
            rows.append(dict(first=M[a][0], second=M[b][0], source=s, conditions=panel,
                             tpr5_difference=delta, low=lo, high=hi, scenes=size,
                             repeats=cfg["repeats"]))
    write("配对检出差.csv", rows)
    print(f"{size} 个场景，{len(rows)} 组配对差值")


def check_geometry():
    # 单张与同图的末层读数是否使用同一套正常统计量。
    with (np.load(ROOT / P["runs"]["r084"] / "params.npz") as a,
          np.load(ROOT / P["runs"]["within"] / "params.npz") as b):
        for left, right in [("deep_sd", "sd"), ("deep_inv", "precision")]:
            np.testing.assert_array_equal(a[left], b[right])
        np.testing.assert_array_equal(a["deep_means"] * a["deep_sd"] + a["deep_mu"], b["means"])


if __name__ == "__main__":
    check_geometry()
    alerts, result = compare()
    overlap(alerts)
