"""逐折校准与逐图计数。主表按攻击条件等权，汇总计数另列。"""
import numpy as np
import pandas as pd

from base074 import (OUT, A, S, TARGETS, check, read, digest, unpack, cutoff)
from scoring074 import COLUMNS, PROBES, ALIAS
import calibrate074 as cal
import scope074 as ev

REPORT = OUT / "results"
NORMALS = ["normal", *S["controls"]]
TAGS = S["conditions"]
XFER = TAGS[:S["transfer_count"]]
SHORT = {name: code for code, name in ALIAS.items()}
LABEL = {"vgg19": "VGG19", "resnet18": "ResNet18", "vit_tiny_patch16": "ViT-Tiny"}
ACTUAL = ["fixed", "strict", "source", "source_strict"]
SCOPES = ["confirm", "pilot", "fold1", "fold2"]


def save(name, rows):
    REPORT.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(rows)
    check(len(df) > 0, name)
    df.to_csv(REPORT / (name+".csv"), index=False, encoding="utf-8", float_format="%.15g")
    return df


def families(target):
    return {"direct": TAGS, **{name: [name+"__"+k for k in XFER] for name in TARGETS[target]["sources"]}}


def alias(target):
    native = SHORT[target]
    return native, "V" if native=="R" else "R"


def pool(filename):
    with np.load(filename, allow_pickle=False) as f:
        return {k: f[k] for k in f.files if not k.startswith("delta_") and k != "signed"}


def panel(target, tags=None):
    if tags is None:
        tags = ev.groups(target)
    q = read(cal.DEST/target/"thresholds.json")
    normal = pool(cal.path(target, "normal"))
    # 只去掉预检的 324 张校准图，主结果中分别按另一折的正常图定阈值。
    n = ~np.isin(normal["ids"], q["cal_ids"]["pilot"])
    groups = {"normal": subset(normal, n)}
    for tag in tags:
        groups[tag] = pool(ev.path(target,tag))
    return groups, q


def subset(arrays, mask):
    return {k: v[mask] for k,v in arrays.items()}


def scope_of(groups, scope):
    def mask(fold):
        if scope == "confirm":
            return np.isin(fold,S["folds"])
        if scope == "pilot":
            return fold == 0
        return fold == int(scope[-1])
    return {tag: subset(g, mask(g["fold"])) for tag,g in groups.items()}


def same_cap(score):
    k = int(len(score)*S["main_alpha"])
    return float(np.partition(score, len(score)-k-1)[-k-1])


def thresholds(q, row, name, rule):
    if rule == "same_fp":
        cut = same_cap(row[name])
        return np.full(3,cut)
    main = "strict" if rule.endswith("strict") else "fixed"
    if rule.startswith("source"):
        return np.full(3,q["limits"]["source"][main][name])
    return np.asarray([q["limits"][k][main][name] for k in ["pilot", "2", "1"]])


def auc(pos, sorted_neg):
    if len(pos) == 0 or len(sorted_neg) == 0:
        return np.nan
    lo = np.searchsorted(sorted_neg, pos, side="left")
    hi = np.searchsorted(sorted_neg, pos, side="right")
    return float((lo+hi).mean()/(2*len(sorted_neg)))


def alignment(base, ids):
    order = np.argsort(base["ids"])
    idx = order[np.searchsorted(base["ids"][order],ids)]
    np.testing.assert_array_equal(base["ids"][idx], ids)
    return idx


def aligned_panel(groups):
    base = groups["normal"]
    return {k: alignment(base,g["ids"]) for k,g in groups.items() if k!="external"}


def comparison_fields(groups, name):
    base = groups["normal"]
    neg = np.sort(base[name])
    wrong = np.sort(base[name][base["pred"] != base["label"]])
    # 事后压力检查。只替换排名参照，保留每个条件的原始正例和检测分数。
    noisy = np.sort(groups["noise_8"][name]) if "noise_8" in groups else None
    result = {}
    for tag,g in groups.items():
        if tag in NORMALS:
            continue
        raw = g[name]
        match = base[name][alignment(base,g["ids"])]
        result[tag] = dict(auc=auc(raw,neg), vs_natural_error=auc(raw,wrong),
                           vs_uniform=auc(raw,noisy) if noisy is not None else np.nan,
                           matched_auc=auc(raw,np.sort(match)), n=len(raw))
    return result


def measure(groups, q, name, rule):
    th = thresholds(q,groups["normal"],name,rule)
    return {k: g[name]>th[g["fold"]] for k,g in groups.items()}


def metrics(target, scope, groups, q, names=COLUMNS, rules=A["rules"]):
    # 保留每一个工作点的样本数。不能把不同阈值下的命中拼成一个结果。
    headers, cells, controls = [], [], []
    ix = aligned_panel(groups)
    base = groups["normal"]
    fam = families(target)
    clean_error = base["pred"] != base["label"]
    for name in names:
        geo = comparison_fields(groups,name)
        for rule in rules:
            meta = dict(target=target, scope=scope, method=name, rule=rule)
            hits = measure(groups,q,name,rule)
            row = {**meta, "normal_n": len(clean_error), "normal_fp": int(hits["normal"].sum())}
            for group in NORMALS:
                if group not in groups:
                    continue
                p = groups[group]
                hit = hits[group]
                row[group] = float(hit.mean())
                wrong = p["pred"] != p["label"]
                if group in S["controls"][1:]:
                    pos=ix[group]
                    np.testing.assert_array_equal(p["label"],base["label"][pos])
                    both_correct=~wrong & ~clean_error[pos]
                    old=hits["normal"][pos]
                    controls.append(dict(**meta,group=group,subset="correct_both",n=int(both_correct.sum()),
                                         alarm=int((both_correct&hit).sum()),before=int((both_correct&old).sum()),
                                         emerged=int((both_correct&~old&hit).sum()),
                                         cleared=int((both_correct&old&~hit).sum())))
                for subset_name, mask in {"all":np.ones_like(wrong), "wrong":wrong, "correct":~wrong}.items():
                    controls.append(dict(**meta, group=group, subset=subset_name, n=int(mask.sum()),
                                         alarm=int(hit[mask].sum())))
                if group=="external":
                    for cl in np.unique(p["label"]):
                        mask = p["label"] == cl
                        controls.append(dict(**meta,group=group,subset="class_"+str(int(cl)),
                                             n=int(mask.sum()),alarm=int(hit[mask].sum())))
            row["natural_wrong_n"] = int(clean_error.sum())
            row["natural_wrong_fp"] = int(hits["normal"][clean_error].sum())
            for tag, stats in geo.items():
                yes = hits[tag]
                other = hits["normal"][ix[tag]]
                cells.append(dict(**meta, tag=tag, **stats, hit=int(yes.sum()),
                                  tpr=float(yes.mean()) if len(yes) else np.nan,
                                  base_fp=int(other.sum()), new_hit=int((yes & ~other).sum())))
            for family, tags in fam.items():
                if not all(k in geo for k in tags):
                    continue
                counts = [len(hits[k]) for k in tags]
                n = sum(counts)
                row[family+"_n"] = n
                row[family+"_hit"] = sum(int(hits[k].sum()) for k in tags)
                row[family] = float(np.mean([hits[k].mean() for k in tags])) if min(counts) else np.nan
                row[family+"_auc"] = float(np.mean([geo[k]["auc"] for k in tags]))
                row[family+"_uniform_auc"] = float(np.mean([geo[k]["vs_uniform"] for k in tags]))
            headers.append(row)
    return headers, cells, controls


def interim(target):
    tags = [k for k in ev.groups(target) if ev.path(target,k).with_suffix(".json").exists()]
    g, q = panel(target,tags)
    g = scope_of(g, "confirm")
    names = [k+"_"+m for m in S["primary"] for k in ("R","V","P","F")] + S["simple"]
    print(target,len(tags),"conditions recorded",tags[-2:])
    for name in names:
        h = measure(g,q,name,"fixed")
        direct = [round(h[t].mean()*100,2) for t in TAGS if t in h]
        print(name, int(h["normal"].sum()), "/", len(h["normal"]), "direct",direct,
              "avg" if len(direct)==len(TAGS) else "partial", round(np.mean(direct),2) if direct else None)


if __name__ == "__main__":
    for target in TARGETS:
        if (cal.DEST/target/"thresholds.json").exists():
            interim(target)
