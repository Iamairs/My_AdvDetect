"""Independent threshold counts, AUROC, class composition and source/score verification."""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from base050 import (Q, OUT, P, SETTINGS, MAIN, PROTOCOLS, CORE, TAGS, KEYS, LAYERS, data,
                     require, save, load, sources, resnet_score)
from spatial050 import read_extra, KEYS_EXTRA, S


def cutoffs(base, key, protocol, alpha):
    t = np.full(3,np.nan)
    for f,g in protocol.items():
        c = sorted(base[key][base["fold"]==g])
        t[f] = c[math.ceil((1-alpha)*(len(c)+1))-1]
    return t


def independent_check(items, name, protocol, keys):
    frame = pd.read_csv(OUT/(name+"_cells.csv"),encoding="utf-8").set_index(["method","tag"])
    base = items["normal"]
    for key in keys:
        t, low = [cutoffs(base,key,protocol,p) for p in (P["alpha"],SETTINGS["alpha_low"])]
        for tag in TAGS:
            a = items[tag]
            use = np.isin(base["fold"][a["ids"]],list(protocol))
            ok = a["success"] & use
            ids = a["ids"][ok]
            folds = base["fold"][ids]
            z,v = base[key][a["ids"][use]],a[key][ok]
            y, x = np.r_[np.zeros(len(z)),np.ones(len(v))],np.r_[z,v]
            fp,tp,_ = roc_curve(y,x,drop_intermediate=False)
            row = frame.loc[key,tag]
            require(len(z)==row.n and len(v)==row.success, "denominator")
            require((v>t[folds]).sum()==row.alarms, (name,key,tag))
            np.testing.assert_allclose([roc_auc_score(y,x),tp[fp<=P["alpha"]].max()],
                                       [row.auroc,row.scan5],atol=1e-12,rtol=1e-12)
            if name!="spatial":
                q = items["q8_"+tag]
                require((v>low[folds]).sum()==row.alarms1, "strict counts")
                np.testing.assert_allclose([(q[key][ok]>t[folds]).mean(),tp[fp<=SETTINGS["alpha_low"]].max()],
                                           [row.q8_fixed,row.scan1],rtol=1e-12)
    return len(frame)


def composition(items):
    clean = items["normal"]
    labels = data.manifest()["class_names"]
    use = np.isin(clean["fold"],list(MAIN))
    wrong = clean["pred"]!=clean["label"]
    classes,quantiles = [],[]
    for k in LAYERS:
        t = cutoffs(clean,k,MAIN,P["alpha"])
        alert = clean[k]>t[clean["fold"]]
        for i,label in enumerate(labels):
            true = use & (clean["label"]==i)
            pred = use & (clean["pred"]==i)
            classes.append(dict(method=k,label=label,true=true.sum(),pred=pred.sum(),
                                fp_true=alert[true].sum(),fp_pred=alert[pred].sum(),
                                wrong_true=wrong[true].sum(),fp_wrong=alert[true & wrong].sum()))
        for tag in CORE:
            a = items[tag]
            mask = use[a["ids"]]
            if tag != "normal":
                mask &= a["success"]
            values = a[k][mask]
            quantiles.append(dict(method=k,tag=tag,count=len(values),median=np.median(values),
                                  p95=np.quantile(values,.95),p99=np.quantile(values,.99),maximum=values.max()))
    save("normal_by_class",classes)
    save("score_quantiles",quantiles)


def check_groups(vgg):
    """Recompute the predicted-group quantile decisions from tail counts, including ties."""
    frame = pd.read_csv(OUT/"class_cells.csv",encoding="utf-8").set_index(["arch","method","tag"])
    summary = pd.read_csv(OUT/"class_summary.csv",encoding="utf-8").set_index(["arch","method"])
    res = {t:resnet_score(t) for t in CORE}
    for arch,items,keys in [("vgg19",vgg,LAYERS),("resnet18",res,Q["resnet"].values())]:
        clean = items["normal"]
        for key in keys:
            for tag in CORE:
                a = items[tag]
                n, hits = 0, 0
                for f,g in MAIN.items():
                    keep = a["fold"]==f
                    if tag!="normal":
                        keep &= a["success"]
                    for j in np.unique(a["pred"][keep]):
                        mask = keep & (a["pred"]==j)
                        ref = clean[key][(clean["fold"]==g) & (clean["pred"]==j)]
                        tail = 1+np.sum(ref[None,:]>=a[key][mask,None],axis=1)
                        hits += int(np.sum(tail <= P["alpha"]*(len(ref)+1)))
                        n += int(mask.sum())
                if tag=="normal":
                    row = summary.loc[arch,key]
                    require(n == row.n and hits == row["false"],"group false alarms")
                else:
                    row = frame.loc[arch,key,tag]
                    require(n==row.n and hits==row.hits,"group hit count")
    return len(frame)


def run():
    items = {t:dict(load(t),**read_extra(t)) for t in CORE}
    items.update({"q8_"+t:load("q8_"+t) for t in TAGS})
    n = {k:independent_check(items,k,p,KEYS) for k,p in PROTOCOLS.items()}
    n["spatial"] = independent_check(items,"spatial",MAIN,KEYS_EXTRA+Q["primary"])
    n["class_diagnostic"] = check_groups(items)
    composition(items)
    logs = [data.read(OUT/"spatial"/(t+".json")) for t in CORE]
    require(all(a["source"]==S for a in logs), "manual replay")
    audit = dict(source=sources("evaluate050.py","paired050.py","audit050.py","verify.yaml",
                                "spatial050.py","test_vgg050.py","class_check050.py"),
                 checked=n,manual_sampled=sum(a["audit"]["sampled"] for a in logs),
                 manual_max_scaled_error=max(a["audit"]["max_error"] for a in logs),
                 predictions=sum(len(items[t]["ids"]) for t in CORE),
                 replay_peak_C=max(a["peak_C"] for a in logs))
    print({k:v for k,v in audit.items() if k!="source"})
    audit["outputs"] = {f.name:data.digest(f) for f in sorted(OUT.glob("*.csv"))}
    data.write(OUT/"audit.json",audit)


if __name__ == "__main__":
    run()
