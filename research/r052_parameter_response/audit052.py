"""Check table values and identities independently of the threshold and AUC helpers."""
import argparse
from math import ceil, floor
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from common052 import (P, E, K, R, F, OUT, HERE, ROOT, TAGS, Dataset, source, data, filename,
                       fingerprint, signatures, require, MODEL)
from fit052 import BASIS, load_fit
from score052 import metadata, read
from evaluate052 import H, inputs, scores, FOLDS, FOCUS

close = np.testing.assert_allclose


def csv(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8",float_precision="round_trip")


def threshold(x,alpha):
    return sorted(x)[ceil((1-alpha)*(len(x)+1))-1]


def binary(p,n):
    target = np.r_[np.ones(len(p)),np.zeros(len(n))]
    values = np.r_[p,n]
    fp,tp,_ = roc_curve(target,values,drop_intermediate=False)
    return [roc_auc_score(target,values),*(max(tp[fp<=q]) for q in E["fpr"])]


def provenance():
    params = load_fit()
    x,y,s = source("fit")
    fit = data.read(BASIS.with_suffix(".json"))
    cfg,inv = data.inventory(MODEL)
    require(inv["checkpoint_sha256"]==fit["weight"]==data.digest(ROOT/cfg["checkpoint"]), "weights")
    require(inv["cache_sha256"]==fit["caches"] and fit["input_sha"]==fingerprint(x) and
            fit["labels"]==fingerprint(y) and fit["scene_n"]==len(set(s)), "fit")
    for kind in ("kernel","gain","head"):
        v = params[kind+"_basis"].astype(float)
        close(v.T@v,np.eye(len(v)),atol=1e-6,rtol=0)
        require(np.all(np.diff(params[kind+"_value"])>=0),kind)
    records = []
    cal = set(read("calibration")["scene"])
    screen = set(read("screen")["scene"])|set(read("screen","external")["scene"])
    held = set(read("held")["scene"])|set(read("held","external")["scene"])
    require(not cal&(screen|held) and not screen&held, "test/calibration scenes")
    for split in ("dev","calibration",*FOLDS):
        tags = ["normal"]
        d = Dataset(split) if split!="dev" else None
        if split in FOLDS:
            tags = H["ordinary"]+list(TAGS)
        if split=="screen":
            tags += ["brightness",*["q8_"+t for t in H["quantized"]]]
        for t in tags:
            if split=="dev":
                x,y,s = source(split)
                info = dict(label=y,scene=s)
            else:
                x,info=d.get(t)
            path=filename(split,t)
            m=data.read(path.with_suffix(".json"))
            a=data.read_pack(path,dict(metadata(split,t),images=fingerprint(x)))
            for k,v in info.items():
                np.testing.assert_array_equal(v,a[k])
            require(m["n"]==len(x) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1,"images")
            for kind in ("kernel","gain","head"):
                close(a[kind+"_total"],a[kind+"_flat"]+a[kind+"_steep"],rtol=1e-6)
                for suffix in ("","all_") if kind!="head" else ("",):
                    key=kind+"_"+suffix
                    require((a[key+"total"]>0).all(), key)
                    close(a[key+"share"],a[key+"flat"]/a[key+"total"],rtol=1e-12)
            if t in F["groups"] and (split=="screen" or t=="dev"):
                validate_finite(t,x)
            if split=="dev":
                validate_finite("dev",x)
            records.append(dict(split=split,tag=t,n=len(x),peak_C=m["peak_C"],images=m["images"],
                                sha=m["sha256"],seconds=m["seconds"],different=m["changed"]))
    return records


def validate_finite(tag,x):
    path=OUT/"finite"/(tag+".npz")
    arrays=data.read_pack(path,dict(source=signatures("finite052.py","response052.py","fit052.py"),
                                   basis=data.digest(BASIS)))
    idx=arrays["index"]
    require(len(idx)==F["sample"]==len(set(idx)),tag)
    require(data.read(path.with_suffix(".json"))["images"]==fingerprint(x[idx]),tag)
    for r in csv("finite/"+tag).itertuples():
        sample=arrays[r.kind+"_"+str(r.amplitude)][int(r.subspace=="permuted")].astype(float)
        require(sample.shape==(F["draws"],2,F["sample"],K["classes"]), tag+" finite draws")
        rms=np.linalg.norm(sample.ravel())/np.sqrt(sample.size)
        close(r.rms,rms,rtol=1e-11)
        close(r.flips,np.sum((sample+arrays["z"]).argmax(-1)!=arrays["z"].argmax(-1)))


def inspect_rows(split,items):
    s=csv(split+"/summary").set_index("method")
    rows=csv(split+"/cells")
    n,c=items["normal"],items["calibration"]
    require(len(rows)==len(TAGS)*len(s) and not rows.duplicated(["tag","method"]).any(),"rows")
    for r in rows.itertuples():
        a=items[r.tag]
        ok=a["success"]
        k=r.method
        p,x=a[k][ok],n[k]
        t,q=[threshold(c[k],alpha) for alpha in E["fpr"]]
        g=s.loc[k]
        require(r.success==len(p) and r.alarms==(p>t).sum() and r.alarms1==(p>q).sum(),"positives")
        require(r.n==len(x) and g.false_alarms==(x>t).sum(),"negatives")
        survive=ok & (n["pred"]==n["label"]) & (a["pred"]!=a["label"])
        require(r.survive_n==survive.sum() and r.survive_hit==(a[k][survive]>t).sum(),r.tag)
        high=ok & (a["confidence"]>=E["high_confidence"])
        require(r.high_n==high.sum() and r.high_hit==(a[k][high]>t).sum(),k)
        close([r.auc,r.scan5,r.scan1],binary(p,x),atol=1e-12)
        close([g.threshold,g.threshold1,g.normal,g.fpr1,r.tpr,r.tpr1],
              [t,q,(x>t).mean(),(x>q).mean(),(p>t).mean(),(p>q).mean()],rtol=1e-12,atol=1e-12)
    avg=rows.groupby("method")[["auc","tpr","tpr1","scan5","scan1"]].mean()
    close(avg,s.loc[avg.index,avg.columns],atol=1e-12)
    six=rows[rows.tag.isin(TAGS[:6])].groupby("method")["tpr"].mean()
    close(six,s.loc[six.index,"six"],atol=1e-12)
    for r in csv(split+"/controls").itertuples():
        a=items[r.tag]
        right=a["pred"]==a["label"]
        use={"all":np.ones_like(right),"correct":right,"wrong":~right}[r.split]
        x=a[r.method][use]
        g=s.loc[r.method]
        require(r.n==len(x) and r.alarms==(x>g.threshold).sum() and r.alarms1==(x>g.threshold1).sum(),
                (r.method,r.tag,r.split))
        if r.split=="all" and r.tag in H["ordinary"]:
            close(g[r.tag],r.alarms/r.n)
    return len(rows)


def check_ordinary(split,items,screen):
    rows=csv(split+"/four_groups")
    for row in rows.itertuples():
        d=items if row.mode_name=="descriptive" else screen
        v=[d[t][row.method] for t in H["ordinary"]]
        lim=max(sorted(x,reverse=True)[floor(len(x)*E["fpr"][0])] for x in v)
        close(row.threshold,lim,rtol=1e-12)
        fp=[sum(items[t][row.method]>lim) for t in H["ordinary"]]
        close([getattr(row,"fp_"+t) for t in H["ordinary"]],fp)
        tp=[(items[t][row.method][items[t]["success"]]>lim).mean() for t in TAGS]
        close([row.six,row.mean_tpr],[np.mean(tp[:6]),np.mean(tp)])
    for r in csv(split+"/overlap").itertuples():
        a=items[r.tag]
        sel=a["success"] if r.tag in TAGS else slice(None)
        def flag(key):
            return (a[key][sel]>threshold(items["calibration"][key],E["fpr"][0])).astype(int)
        b=np.bincount(flag(H["secondary"])*2+flag(r.reference),minlength=4)
        require(b.sum()==r.n and b.tolist()==[r.neither,r.only_reference,r.only_share,r.both],"overlap")
    for r in csv(split+"/decomposition").itertuples():
        close(r.numerator/r.denominator,r.fraction,rtol=1e-10)
    return len(rows)


def check_quant(items):
    qs={t:scores("screen","q8_"+t) for t in H["quantized"]}
    rows=csv("screen/quantized")
    for r in rows.itertuples():
        a,q,n=items[r.tag],qs[r.tag],items["normal"]
        ok=a["success"]
        kept=ok & (n["pred"]==n["label"]) & (a["pred"]!=a["label"]) & (q["pred"]!=q["label"])
        t=threshold(items["calibration"][r.method],E["fpr"][0])
        require(r.common==kept.sum() and r.success==ok.sum(),r.tag)
        close([r.before,r.after,r.fixed_before,r.fixed_after],
              [(z[r.method][mask]>t).sum() for mask in (kept,ok) for z in (a,q)])
        close(r.auc,binary(q[r.method][kept],n[r.method])[0])
    return len(rows)


def check_repeats(items):
    from repeat052 import load, SEEDS, ROLES, S
    rows=csv("stability/seeds")
    for seed in SEEDS:
        a={t:load(seed,t) for t in ROLES}
        for t in ROLES:
            for k in ("ids","success"):
                np.testing.assert_array_equal(a[t][k],items[t][k])
        for r in rows[rows.seed==seed].itertuples():
            k=r.method
            lim=threshold(a["calibration"][k],E["fpr"][0])
            x=[a[t][k][a[t]["success"]] for t in TAGS]
            tp=[(v>lim).mean() for v in x]
            close([r.threshold,r.six,r.tpr,r.auc],[lim,np.mean(tp[:6]),np.mean(tp),
                  np.mean([binary(v,a["normal"][k])[0] for v in x])],rtol=1e-11)
            close([getattr(r,t) for t in H["ordinary"]],[(a[t][k]>lim).mean() for t in H["ordinary"]])
        if seed==K["basis_seed"]:
            for t in ROLES:
                for k in ("kernel_flat",H["secondary"]):
                    close(a[t][k],items[t][k],rtol=2e-5)
    require(len(rows)==len(S["diagnostics"])*len(SEEDS),"seed count")
    return len(rows)


def main(repeats):
    screens={s:inputs(s) for s in FOLDS}
    counts={}
    for s,a in screens.items():
        counts[s]=inspect_rows(s,a)
        counts[s+"_four"]=check_ordinary(s,a,screens["screen"])
    counts["quant"]=check_quant(screens["screen"])
    if repeats:
        counts["seeds"]=check_repeats(screens["held"])
    roles=provenance()
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,encoding="utf-8").strip()
    files={p.name:data.digest(p) for p in HERE.iterdir() if p.suffix in (".py",".yaml")}
    products={p.relative_to(OUT).as_posix():data.digest(p) for p in OUT.rglob("*")
              if p.suffix in (".csv",".npz",".png")}
    data.write(OUT/("verification.json" if repeats else "core_verification.json"),
               dict(base=P["base_commit"],checked_from=revision,checks=counts,roles=roles,
                    sources=files,products=products,weight=P["weight"]))
    print("verified",counts,"packs",len(roles),"peak",max(a["peak_C"] for a in roles),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--repeats",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(R["cpu_threads"]):
        main(args.repeats)
