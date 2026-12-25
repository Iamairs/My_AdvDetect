"""Independent checks of experiment denominators, thresholds, real-image scores and ranks."""
import math
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from experiment import MODEL, HERE, P, OUT, TAGS, data, require, classifier, identity
from evaluate047 import ALL, get
from methods import S


def table(name):
    return pd.read_csv(OUT/(name+".csv"), encoding="utf-8", float_precision="round_trip")


def confirm_tables():
    ref, extra = get("normal"),get("external")
    clean = table("normal").set_index(["method","role"])
    metric = table("metrics").set_index(["tag","method"])
    quant = table("quantized").set_index(["tag","method"])
    summary = table("summary").set_index("method")
    thresholds = {}
    for k in ALL:
        threshold = []
        for fold in range(3):
            vals = sorted(ref[k][ref["fold"]==(fold+1)%3])
            threshold.append(vals[math.ceil((1-P["alpha"])*(len(vals)+1))-1])
        thresholds[k] = np.array(threshold)
        for a, key in ((ref,"normal"), (extra,"external")):
            hit = a[k] > thresholds[k][a["fold"]]
            for mask, role in [(a["pred"]!=a["label"], key+"_wrong"), (np.ones(len(hit),bool),key)]:
                z = clean.loc[(k,role)]
                require(mask.sum()==z.n and hit[mask].sum()==z.alarms, (k,role))
        for col in ("tpr","auroc","tpr5"):
            np.testing.assert_allclose(summary.loc[k,col],metric.xs(k,level=1)[col].mean(),atol=1e-12)
    checked, positive, same, matches = 0,0,0,set()
    from evaluate047 import matched
    for tag,n in zip(TAGS,P["expected_success"],strict=True):
        a, b = get(tag), get("q8_"+tag)
        legacy = data.subset(MODEL,tag)
        for k in ("ids","label","pred","success","fold","scene"):
            np.testing.assert_array_equal(a[k],legacy[k])
        ids, mask = a["ids"], a["success"]
        valid = ref["pred"][ids]==a["label"]
        remained = mask & (b["pred"]!=b["label"]) & valid
        require(mask.sum()==n and (valid[mask] & (a["pred"][mask]!=a["label"][mask])).all(),tag)
        positive += n
        same += int(remained.sum())
        i,j = matched(a,ref)
        require((a["scene"][i]!=ref["scene"][j]).all() and
                (a["pred"][i]==ref["pred"][j]).all() and (ref["pred"][j]!=ref["label"][j]).all(),tag)
        matches.update(j.tolist())
        for k in ALL:
            row = metric.loc[(tag,k)]
            y = np.r_[np.zeros(len(ids)),np.ones(n)]
            z = np.r_[ref[k][ids],a[k][mask]]
            roc = roc_auc_score(y,z)
            require(abs(roc-row.auroc)<1e-12, (tag,k,roc,row.auroc))
            threshold = thresholds[k][ref["fold"][ids]]
            flags = a[k]>threshold
            require(flags[mask].sum()==row.alarms and row.successful==n, (tag,k))
            require(abs(flags[mask].mean()-row.tpr)<1e-12, (tag,k))
            qr = quant.loc[(tag,k)]
            hit = b[k]>threshold
            require(qr.survived==remained.sum() and abs(qr.tpr_after-hit[remained].mean())<1e-12
                    and abs(qr.tpr_fixed-hit[mask].mean())<1e-12,(tag,k))
            checked += 1
    return dict(rows=checked, successes=positive, q8_retained=same, unique_natural_matches=len(matches))


@torch.inference_mode()
def confirm_inputs():
    # Standard forward via FC pre-hook, direct matrix expression, double-precision pixel loops.
    from precision047 import recompute
    net = classifier().cpu().double()
    gpu = classifier()
    params = data.read_pack(OUT/"params.npz", dict(source=identity("fit.py")))
    x0 = data.clean("normal")
    errors = {k:0. for k in ("derivative","maha","period")}
    reported, fp32_errors, replay, regrouped = (errors.copy() for _ in range(4))
    clean = get("normal")
    h = []
    hook = net.backbone.fc.register_forward_pre_hook(lambda layer, args:h.append(args[0].numpy()))
    count = 0
    for tag in ("normal","pgd_4_255","cw"):
        a = get(tag)
        j = np.linspace(0,len(a["ids"])-1,P["batch"],dtype=int)
        images = x0 if tag=="normal" else data.cached(MODEL,tag,x0)
        x = images[j]
        fp32 = data.read_pack(OUT/"fp32"/(tag+".npz"),dict(source=identity("fit.py","precision047.py"),
                                                        params=data.digest(OUT/"params.npz")))
        pace = data.Pace()
        mixed = recompute(gpu,x,params,pace)
        # The last batch has 9 or 5 chips. Keep the original batch size and positions.
        selected = []
        for i in j:
            start = i // P["batch"] * P["batch"]
            selected.append(recompute(gpu,images[start:start+P["batch"]],params,pace))
        same = {k:np.array([s[k][i%P["batch"]] for s,i in zip(selected,j)]) for k in mixed}
        require(np.array_equal(same["pred"],a["pred"][j]), "predictions")
        net(torch.as_tensor(x,dtype=torch.double))
        z = (h.pop()-params["mu"])/params["sd"]
        d = z[:,None]-params["means"]
        maha = ((d @ params["precision"]) * d).sum(-1).min(1)
        derivative = z @ params["weights"][:,0]
        b,p = S["border"],S["primary"]
        products = []
        for axis in (2,1):
            v = np.diff(x[:,0].astype(float),axis=axis)
            u = v[:,b:128-b,b:128-b]
            for lag in S["lags"]:
                offset = np.roll(v,-lag,axis=axis)[:,b:128-b,b:128-b]
                m = np.array([(u*offset)[:,i::p,l::p].mean((1,2)) for i in range(p) for l in range(p)]).T
                products.append(m-m.mean(1,keepdims=True))
        period = ((np.stack(products,axis=1)-params["center_p2"])*params["template_p2"]).sum((1,2))
        for key,val in (("period",period),("derivative",derivative),("maha",maha)):
            scale = np.std(clean[key])
            def error(u, v):
                return float(np.max(np.abs(u-v))/scale)
            reported[key] = max(reported[key],error(val,a[key][j]))
            target = fp32[key][j] if key in fp32 else a[key][j]
            fp32_errors[key] = max(fp32_errors[key],error(val,target))
            replay[key] = max(replay[key],error(same.get(key,val),a[key][j]))
            regrouped[key] = max(regrouped[key],error(mixed.get(key,val),a[key][j]))
        count += len(x)
    hook.remove()
    print("CPU vs historical / FP32, matched replay, regrouped",reported,fp32_errors,replay,regrouped,flush=True)
    require(max(fp32_errors.values())<0.001, "CPU vs FP32")
    require(max(replay.values())<0.001, "matched-precision replay")
    return dict(sample_count=count, original_vs_cpu=reported, original_passed=max(reported.values())<0.001,
                fp32_vs_cpu=fp32_errors, matched_precision=replay, changed_batches=regrouped)


def main():
    torch.set_num_threads(2)
    checks = confirm_tables()
    checks.update(confirm_inputs())
    meta = data.read(OUT/"inputs.json")
    require(meta["source"]==identity("fit.py","capture047.py"),"capture changed")
    data.read_pack(OUT/"paired_only.npz",dict(source=identity("fit.py","capture047.py","diagnose.py")))
    require(len(table("trace"))==2*len(table("trace").fraction.unique()),"trace")
    for f in [HERE/"protocol.yaml",HERE/"trace.yaml",data.CONFIG]:
        name = "source_splits.yaml" if f==data.CONFIG else f.name
        (OUT/name).write_text(f.read_text(encoding="utf-8"),encoding="utf-8")
    files = {f.relative_to(OUT).as_posix():data.digest(f) for f in OUT.rglob("*")
             if f.is_file() and f.name!="verification.json"}
    print(checks, flush=True)
    data.write(OUT/"verification.json",dict(checks=checks,
               code={f.name:data.digest(f) for f in HERE.iterdir() if f.suffix in (".py",".yaml")},
               outputs=files))


if __name__=="__main__":
    main()
