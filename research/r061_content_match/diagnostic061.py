"""After the primary pilot: check the same underlying images and uncertainty across scenes.

All intervals describe these fixed, already inspected detectors. A training seed is not a new sample.
"""
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

from base061 import check, read, write, digest, source, OUT, M, P, archive, hash_array
from pairs061 import rms
from model061 import S, E, T
from split061 import partition, group, native, WORK
from report061 import NETS, KEY, table, threshold, REPORT
from evaluate061 import TEST



def read_slice(tags):
    d = source()
    out = {}
    for t in tags:
        out[t]=d.read_pack(TEST/(t+".npz"),dict(tag=t))
    return out


def ratio(values):
    return np.divide(values[:,0]+values[:,1],values[:,2]+values[:,3])


def previous():
    pilot=read(OUT/"pilot.json")
    d=source()
    n,_=archive("scores/screen/normal")
    cal,_=archive("scores/calibration/normal")
    cutoff=pilot["calibration"]
    check(cutoff==np.sort(cal[M["score"]])[int(np.ceil((len(cal["ids"])+1)*(1-M["alpha"])))-1],
          "cutoff")
    pairs=np.array(pilot["pairs"])
    rows=[]
    for f in sorted((OUT/"screen").glob("*.npz")):
        rec=d.read_pack(f,dict(basis=P["basis"],threshold=cutoff))
        np.testing.assert_array_equal(n["ids"][pairs],rec["ids"])
        np.testing.assert_array_equal(n["scene"][pairs],rec["scene"])
        check(len(set(rec["scene"].ravel()))==rec["scene"].size,"repeated parent")
        raw=rec["share"]
        r=ratio(raw)
        w=rec["pred"]!=np.tile(rec["label"],2)
        both=w[:,:2]&w[:,2:]
        valid=rec.get("source_success",np.zeros_like(both)) & w[:,:2] & (n["pred"][pairs]==rec["label"])
        if f.stem.endswith("_interior"):
            # Roundoff of subtracting two float32 images alone can affect a near-zero residual.
            np.testing.assert_allclose(rec["rms"][:,:2],rec["rms"][:,[3,2]],atol=3e-8,rtol=2e-6)
        ci=binomtest(int((r>1).sum()),len(r)).proportion_ci(confidence_level=M["level"])
        rows.append(dict(tag=f.stem,win=int((r>1).sum()),n=len(r),median_ratio=np.median(r),
                         exact_low=ci.low,exact_high=ci.high,original=int((raw[:,:2]>cutoff).sum()),
                         swapped=int((raw[:,2:]>cutoff).sum()),both_wrong=int(both.sum()),
                         same_base_higher=int((both&(raw[:,:2]>raw[:,2:])).sum()),
                         original_success=int(valid.sum()),alerts_success=int(((raw[:,:2]>cutoff)&valid).sum())))
    return table("matched_recheck",rows)


def group_bootstrap(ids,seed):
    keys,inv=np.unique(ids,return_inverse=True)
    rng=np.random.default_rng(seed)
    draws=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=E["resamples"])
    w=draws[:,inv].astype(float)
    return w/w.sum(1,keepdims=True)


def spread(d,w):
    values=w@d
    tail=(1-M["level"])/2
    return [float(d.mean()),*np.quantile(values,[tail,1-tail]).tolist()]


def operating_modes(r):
    for rule,origin in zip(E["rules"],["cal","normal"],strict=True):
        for key in [*NETS,"gap","share"]:
            keys=[f"{key}_{seed}" for seed in T["seeds"]] if key in NETS else [key]
            cutoffs=[threshold(r[origin][k],rule) for k in keys]
            def alerts(tag,sel,rounded=False):
                prefix="q8_" if rounded else ""
                return np.column_stack([r[tag][prefix+k][sel]>c for k,c in zip(keys,cutoffs,strict=True)])
            yield rule,key,alerts


def same_images(r):
    src,tgt,n=r[S["fit"]],r["transfer"],r["normal"]
    for k in ["ids","label","scene"]:
        np.testing.assert_array_equal(src[k],tgt[k])
        np.testing.assert_array_equal(n[k],src[k])
    both=src["used"]&tgt["used"]
    check(both.sum()>0,"empty intersection")
    boot=group_bootstrap(n["scene"][both],E["seed"])
    totals=[]
    differences=[]
    sections={}
    for rule,key,fn in operating_modes(r):
        a=fn(S["fit"],both)
        b=fn("transfer",both)
        ordinary=fn("normal",both)
        for j in range(a.shape[1]):
            totals.append(dict(rule=rule,method=key,seed=T["seeds"][j] if key in NETS else 0,
                         n=len(a),scenes=len(set(n["scene"][both])),normal=int(ordinary[:,j].sum()),
                         direct=int(a[:,j].sum()),transfer=int(b[:,j].sum()),
                         both=int((a[:,j]&b[:,j]).sum()),neither=int((~a[:,j]&~b[:,j]).sum()),
                         direct_only=int((a[:,j]&~b[:,j]).sum()),transfer_only=int((~a[:,j]&b[:,j]).sum())))
        sections[rule,key]=b.mean(1)
        value,lo,hi=spread(a.mean(1)-b.mean(1),boot)
        differences.append(dict(rule=rule,method=key,reference="own_transfer",stat="direct_minus_transfer",
                                mean=value,low=lo,high=hi))
    for rule in E["rules"]:
        for name in [*NETS,"share","gap"]:
            if name==KEY:
                continue
            value,lo,hi=spread(sections[rule,KEY]-sections[rule,name],boot)
            differences.append(dict(rule=rule,method=KEY,reference=name,stat="transfer_gain",
                                    mean=value,low=lo,high=hi))
    table("same_inputs",totals)
    delta=table("scene_intervals",differences)
    print("same images",int(both.sum()),len(set(n["scene"][both])))
    print(delta[(delta.method==KEY)&(delta.rule=="equal_fpr")].round(4).to_string(index=False))
    return both


def image_strength(r,sel):
    d=source()
    raw=d.clean("normal")
    scenes=partition(d)["check"]
    x,y,a,b=native(d,raw,scenes)
    z,c=group(d,raw,"transfer",scenes)
    for key,images in [("normal",x),(S["fit"],y),("transfer",z)]:
        meta=read(TEST/(key+".json"))
        check(hash_array(images)==meta["pixels"],key)
    for k in ("ids","label","scene"):
        np.testing.assert_array_equal(a[k],c[k])
        np.testing.assert_array_equal(a[k],r["normal"][k])
    strength={}
    for tag,q in [(S["fit"],y),("transfer",z)]:
        h=(q-x)[sel]
        strength[tag]=rms(h)*255
        print(tag,"RMS x255",np.quantile(strength[tag],[0,.25,.5,.75,1]))
        check(abs(h).max()<=S["uniform"]+1e-6,"budget")
    diff=[]
    for k in [*NETS,"share","gap"]:
        for seed in (T["seeds"] if k in NETS else [0]):
            m=k+"_"+str(seed) if seed else k
            u=r[S["fit"]][m][sel]
            v=r["transfer"][m][sel]
            failed=u<=v
            diff.append(dict(method=k,seed=seed,n=len(u),higher=int((~failed).sum()),
                             transfer_higher_rms=int((strength["transfer"]>=strength[S["fit"]]).sum()),
                             direct_median=np.median(u),transfer_median=np.median(v),
                             clean_median=np.median(r["normal"][m][sel])))
    table("same_inputs_strength",diff)
    return {k:np.quantile(v,[0,.25,.5,.75,1]).tolist() for k,v in strength.items()}


def main():
    r=read_slice(["cal","normal",S["fit"],"transfer"])
    pairs=previous()
    same=same_images(r)
    power=image_strength(r,same)
    write(REPORT/"diagnosis.json",dict(sources=digest(Path(__file__)),inputs={
        k:digest(TEST/(k+".npz")) for k in r},same=int(same.sum()),power=power,
        files={k:digest(REPORT/(k+".csv")) for k in ("matched_recheck","same_inputs",
                   "scene_intervals","same_inputs_strength")}))
    print(pairs[pairs.tag.str.endswith("full")].round(4).to_string(index=False))


if __name__=="__main__":
    main()
