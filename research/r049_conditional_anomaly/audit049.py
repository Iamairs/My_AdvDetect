"""Read-only verification of the radiometric finding and influence of the two darkest fit scenes."""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits
from base049 import (OUT, Q, P, SETTINGS, TAGS, ROLES, config, data, require, load_result, sources, save)
from amplitude049 import prepare

A = config("audit.yaml")
METHODS = A["scores"]


def regress(a, ref, k):
    # Independent fit using an explicit unpenalized intercept and two penalty rows.
    z = a["log_median"]
    u, s = z[ref].mean(), z[ref].std(ddof=1)
    v = (z[ref]-u)/s
    X = np.column_stack((np.ones(len(v)),v,v**2))
    extra = np.diag([0.0,1.0,1.0])[1:]*np.sqrt(Q["smoothing"])
    target = np.log(a[k][ref])
    w = np.linalg.lstsq(np.vstack((X,extra)), np.r_[target,0,0], rcond=None)[0]
    return u,s,w[1],w[2]


def score(a, k, params):
    if params is None:
        return a[k]
    u,s,b,c = params
    z = (a["log_median"]-u)/s
    return np.log(a[k])-z*(b+c*z)


def thresholds(base, z, level):
    result = np.full(3,np.nan)
    for f,g in SETTINGS["protocols"]["confirm"].items():
        cal = np.sort(z[base["fold"] == g])
        result[f] = cal[math.ceil((1-level)*(1+len(cal)))-1]
    return result


def review(items, raw):
    a = items["normal"]
    ref = a["fold"] == Q["reference_fold"]
    test = ~ref
    label = data.manifest()["class_names"].index(A["target_class"])
    dark = []
    for i in np.argsort(np.where(ref, a["median"], np.inf)):
        if a["scene"][i] not in dark:
            dark.append(a["scene"][i])
        if len(dark) == max(A["omit_dark_scenes"]):
            break
    rows, cells, fp = [], [], []
    for k in METHODS:
        for omit in [None, *A["omit_dark_scenes"]]:
            keep = ref & ~np.isin(a["scene"],dark[:omit]) if omit is not None else ref
            params = regress(a,keep,k) if omit is not None else None
            z = score(a,k,params)
            t,t1 = [thresholds(a,z,level) for level in Q["levels"]]
            check_key = k if omit is None else k+"_"+A["coefficient"]
            condition = "unadjusted" if omit is None else "omit_"+str(omit)
            limits = t[a["fold"]]
            limits1 = t1[a["fold"]]
            hit = z > limits
            hit1 = z > limits1
            for group, idx in [("all",test),("target",test & (a["label"] == label)),
                               ("other",test & (a["label"] != label))]:
                fp.append(dict(method=k, condition=condition, group=group, n=idx.sum(),
                               fp=hit[idx].sum(), fp1=hit1[idx].sum()))
            entries = []
            for tag in TAGS:
                b = items[tag]
                v = score(b,k,params)
                use = test[b["ids"]]
                ok = use & b["success"]
                x = b["ids"][ok]
                d = v[ok]
                n = z[b["ids"][use]]
                y, values = np.r_[np.ones(len(d)),np.zeros(len(n))], np.r_[d,n]
                fpr,tpr,_ = roc_curve(y, values, drop_intermediate=False)
                r = dict(auroc=roc_auc_score(y,values), tpr=np.mean(d > limits[x]),
                         tpr1=np.mean(d > limits1[x]), scan5=tpr[fpr <= Q["levels"][0]].max(),
                         scan1=tpr[fpr <= Q["levels"][1]].max())
                high = 1-b["msp"][ok] >= P["high_conf"]
                cells.append(dict(method=k, condition=condition, tag=tag, success=ok.sum(), **r,
                                  high=high.sum(), hits_high=(d[high] > limits[x[high]]).sum()))
                entries.append(r)
                if omit in (None,0):
                    saved = raw.loc[check_key,tag]
                    require(saved.success == len(d) and saved.n == len(n),tag)
                    np.testing.assert_allclose([saved[p] for p in r],list(r.values()),atol=1e-12,rtol=1e-12)
            rows.append(dict(method=k, condition=condition, fits=keep.sum(),
                             quadratic=params[-1] if params else np.nan,
                             fpr=hit[test].mean(), fpr1=hit1[test].mean(),
                             **{p:np.mean([e[p] for e in entries]) for p in entries[0]}))
    save("influence_counts", fp)
    save("influence_cells", cells)
    print(save("influence",rows).round(5).to_string(index=False))
    return dark


def main():
    tags = ["normal",*TAGS]
    # prepare() reads the existing hashed brightness summaries, not the source images.
    require(all((OUT/"amplitude"/(k+".npz")).is_file() for k in tags), "precomputed statistics")
    items = {k:dict(load_result(k), **prepare(k,None)) for k in tags}
    raw = pd.read_csv(OUT/(A["report"]+"_cells.csv"), encoding="utf-8").set_index(["method","tag"])
    dark = review(items,raw)
    data.write(OUT/"audit.json",dict(omitted_in_fit_only=dark,
               source=sources("amplitude049.py","check_amplitude049.py","amplitude_confirm.yaml",
                              "audit049.py","audit.yaml"),
               input_stats={t:data.digest(OUT/"amplitude"/(t+".npz")) for t in ROLES},
               verified_rows=2*len(METHODS)*len(TAGS),
               test_count=int((items["normal"]["fold"] != Q["reference_fold"]).sum())))


if __name__ == "__main__":
    with threadpool_limits(Q["threads"]):
        main()
