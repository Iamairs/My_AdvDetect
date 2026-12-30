"""父场景成组重抽。行和阈值均重新加权，模型及其拟合统计量不变。"""
import numpy as np

from metrics074 import A, S, TARGETS, TAGS, NORMALS, families, panel, scope_of, save, check, alias, ev
from base074 import stamp

# 前两个为预设主要读数。change 是首次直接条件完成后追加区间的原有诊断分数。
KINDS = ("response", "joint", "change")
METHODS = [f"{k}_{t}" for k in "RVFP" for t in KINDS] + ["score_state","md"]


def draws(ordinary, seed, size):
    # 第 0 行是无重抽的观测值，用于与主表独立比对。
    rng = np.random.default_rng(seed)
    samples, table = [], {}
    for part in S["folds"]:
        scenes = np.unique(ordinary["scene"][ordinary["fold"]==part])
        check(not table.keys() & set(scenes), "mixed partitions")
        table.update({s:len(table)+k for k,s in enumerate(scenes)})
        n = len(scenes)
        sample = rng.multinomial(n, np.full(n,1/n), size=size)
        samples.append(np.vstack([np.ones(n, int), sample]))
    return np.ascontiguousarray(np.hstack(samples).T,dtype=np.int16), table


def limits(vals, keys, weights, same=False):
    order = np.argsort(vals)
    total = np.cumsum(weights[keys[order]], axis=0, dtype=np.int32)
    n = total[-1]
    if same:
        rank = n - np.floor(n*S["main_alpha"]).astype(int)
    else:
        rank = np.ceil((n+1)*(1-S["main_alpha"])).astype(int)
    check(np.all((rank >= 1) & (rank <= n)), "bootstrap rank")
    return vals[order[np.argmax(total >= rank[None,:], axis=0)]]


def rates(g, index, weights, name, cuts):
    # 按场景权重统计各折检出数，两个工作点共享分母。
    num = np.zeros((2, weights.shape[1]))
    den = np.zeros(weights.shape[1])
    for part in S["folds"]:
        use = g["fold"] == part
        w = weights[index[use]]
        s = g[name][use,None]
        den += w.sum(0)
        for j,cut in enumerate(cuts[part]):
            num[j] += (w*(s>cut)).sum(0)
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)


def replicate(target, g):
    z = g["normal"]
    mult, lookup = draws(z, A["seed"], A["draws"])
    groups = {k:v for k,v in g.items() if not k.startswith("q8__")}
    indices = {tag:np.array([lookup[s] for s in row["scene"]]) for tag,row in groups.items()}
    out = {}
    for name in METHODS:
        cuts = {}
        same = limits(z[name],indices["normal"],mult,True)
        for k in S["folds"]:
            train = z["fold"]!=k
            cuts[k] = (limits(z[name][train],indices["normal"][train],mult),same)
        obs = {tag:rates(row, indices[tag],mult,name,cuts) for tag,row in groups.items()}
        for label, tags in families(target).items():
            obs[label] = np.mean([obs[k] for k in tags],axis=0)
        out[name] = obs
    return out


def report(rows, target, rule, tag, left, right, x):
    v = x[1:]
    low, high = np.nanquantile(v,A["interval"])
    rows.append(dict(target=target, rule=rule, group=tag, method=left, reference=right,
                     point=float(x[0]), lower=low, upper=high, draws=int(np.isfinite(v).sum())))


def intervals(all_obs, summary):
    rows = []
    for target, obs in all_obs.items():
        own, other = alias(target)
        comparisons = []
        for kind in KINDS:
            for a,c in [(own,other),(own,"P"),(own,"F"),(other,"P"),(other,"F")]:
                comparisons.append((a+"_"+kind,c+"_"+kind))
        for code in (own,other):
            comparisons.extend([(code+"_joint", peer) for peer in ["score_state","md",code+"_response",code+"_change"]])
            comparisons.extend([(code+"_change", peer) for peer in ["score_state","md",code+"_response"]])
        # 两边的攻击分数齐备后，补看像素训练相对不改图的收益；沿用同一组重抽。
        comparisons.extend(("P_joint",k) for k in ("score_state","md","F_joint","P_change"))
        for j,rule in enumerate(["fixed","same_fp"]):
            main = summary[(summary.target==target)&(summary.scope=="confirm")&(summary.rule==rule)]
            main = main.set_index("method")
            for tag in obs["R_joint"]:
                for left,right in comparisons:
                    report(rows,target,rule,tag,left,right,obs[left][tag][j]-obs[right][tag][j])
                for name in METHODS:
                    x = obs[name][tag][j]
                    if tag in main.columns:
                        np.testing.assert_allclose(x[0],main.loc[name,tag],atol=1e-12)
                    report(rows,target,rule,tag,name,"",x)
                # 每次重抽都与该次更强的简单对照比较，额外列出分别对照的结果。
                for kind in KINDS:
                    best = np.maximum(obs["P_"+kind][tag][j],obs["F_"+kind][tag][j])
                    for code in [own,other]:
                        name = code+"_"+kind
                        report(rows,target,rule,tag,name,"best_simple",obs[name][tag][j]-best)
    # 交互量用同一场景抽样，直接攻击在两个目标上仍是各自的成功集合。
    for j,rule in enumerate(["fixed","same_fp"]):
        for tag in ["direct",*TAGS,*NORMALS]:
            for kind in KINDS:
                diff = {}
                for target,o in all_obs.items():
                    diff[target] = o["V_"+kind][tag][j]-o["R_"+kind][tag][j]
                report(rows,"interaction",rule,tag,"V_minus_R_"+kind,"vgg19_minus_resnet18",
                       diff["vgg19"]-diff["resnet18"])
    return save("paired_intervals",rows)


def run(summary):
    data = {}
    for target in TARGETS:
        print(stamp(),target,"paired calibration bootstrap",flush=True)
        data[target] = replicate(target,scope_of(panel(target)[0],"confirm"))
    return intervals(data,summary)


if __name__ == "__main__":
    import pandas as pd
    from metrics074 import REPORT
    ev.complete()
    run(pd.read_csv(REPORT/"summary.csv",encoding="utf-8"))
