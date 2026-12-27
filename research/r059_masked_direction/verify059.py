"""No extra samples. Check blind inputs, sign reversal, alignment and counts independently."""
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from core059 import (
    D, Q, N, ROOT, OUT, DEV, INFO, check, signature, write, read, digest, basis, estimate, features,
    groups, hidden, obscure, haar, source, setup,
)
from pilot059 import SCORES
from train059 import reload
from arrange059 import ART, WEIGHT, B, Neighbors, standardize, target, split


def checks():
    torch.manual_seed(591)
    a = torch.randint(0,128,(1,1,128,128),dtype=torch.float32)/128
    mask = hidden(torch.arange(N["groups"]),groups("cpu"))
    check(torch.all(mask.sum(0)==1),"partition")
    cell = mask[0:1]
    swapped = torch.nn.functional.pixel_shuffle(torch.where(cell,
        torch.nn.functional.pixel_unshuffle(a,2).flip(1),torch.nn.functional.pixel_unshuffle(a,2)),2)
    check(not torch.equal(haar(swapped),haar(a)), "nontrivial intervention")
    v, w = [obscure(x,cell) for x in (a, swapped)]
    torch.testing.assert_close(v,w,rtol=0,atol=0)
    torch.testing.assert_close(features(v,cell),features(w,cell),rtol=0,atol=0)
    q = torch.nn.functional.normalize(torch.randn(9,3))
    coeff = torch.randn(15,N["basis"])
    torch.testing.assert_close(estimate(coeff,-q),-estimate(coeff,q))
    torch.testing.assert_close(basis(q).shape[-1],N["basis"])
    model, _ = reload()
    check(not model.training,"loaded")
    saved = torch.load(WEIGHT,map_location="cpu",weights_only=True)
    m = Neighbors(True).eval()
    m.load_state_dict({k.removeprefix("learned."):v for k,v in saved["nets"].items()
                       if k.startswith("learned.")})
    low,high = split(a)
    f1 = standardize(low,high)
    f2 = standardize(low, high[...,torch.randperm(high.shape[-2]),:])
    with torch.no_grad():
        torch.testing.assert_close(m(*f1),m(*f2),atol=1e-5,rtol=1e-5)
        check(float((target(*f1[:2])-target(*f2[:2])).abs().mean())>0.01,"hidden order")


def verify_results(data,path):
    rows = pd.read_csv(path,encoding="utf-8",float_precision="round_trip")
    for r in rows.itertuples():
        src = "cal" if r.rule=="development" else "normal"
        values = data[r.method]
        ref = sorted(values[data["tag"]==src].tolist())
        ix = int(np.ceil((len(ref)+(src=="cal"))*(1-Q["alpha"])))-1
        q = ref[ix]
        np.testing.assert_allclose(q,r.cutoff)
        keep = (data["tag"]==r.tag)&data["success"]
        check(np.sum(keep)==r.n and np.count_nonzero(values[keep]>q)==r.k, "counts")
        if np.isfinite(r.auc):
            valid = (data["tag"]=="normal") | keep
            np.testing.assert_allclose(roc_auc_score(keep[valid],values[valid]),r.auc)
    return len(rows)


def matched_ranks(data):
    parent = ROOT / "research/r058_context_prediction/protocol.yaml"
    prior = ROOT / yaml.safe_load(parent.read_text(encoding="utf-8"))["output"] / "frozen"
    rows = []
    for t in np.unique(data["tag"]):
        select = (data["tag"]==t)&data["success"]
        p, y = data["pred"][select],data["label"][select]
        r = np.full(len(y),-1)
        if t!="transfer":
            k = "normal" if t in ["cal","wrong"] else t
            file = prior/(k+".npz")
            meta = read(file.with_suffix(".json"))
            check(digest(file)==meta["sha256"] and meta["classifier"]==INFO["weight"],t)
            with np.load(file,allow_pickle=False) as f:
                lookup = {v:i for i,v in enumerate(f["ids"])}
                ix = [lookup[v] for v in data["ids"][select]]
                for key in ["label","fold","scene","pred"]:
                    check(np.array_equal(f[key][ix],data[key][select]),key)
                z = f["z"][ix]
                r = (z>z[np.arange(len(z)),y,None]).sum(1)+1
        for method in ["centered","raw","linear","shuffled"]:
            z = data["pair_"+method][select]
            i,j=np.triu_indices(len(INFO["classes"]),1)
            top = np.argmax(np.abs(z),1)
            signed = z[np.arange(len(z)),top]
            np.testing.assert_allclose(abs(signed),data[method][select])
            high = np.where(signed>0,i[top],j[top])
            low = np.where(signed>0,j[top],i[top])
            rows.append(dict(tag=t,method=method,n=len(y),boost=int(sum(high==p)),lower=int(sum(low==y)),
                             both=int(sum((high==p)&(low==y))),ties=int(((abs(z)==abs(signed[:,None])).sum(1)>1).sum()),
                             rank2=int(sum(r==2)) if r.min()>0 else np.nan,
                             rank_median=np.median(r) if r.min()>0 else np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT/"directions.csv",index=False,encoding="utf-8")
    print(tab[(tab.method=="centered") | (tab.tag=="pgd_4_255")].to_string(index=False))


def main():
    setup()
    checks()
    d = source()
    data = d.read_pack(SCORES)
    b = d.read_pack(ART/"scores.npz")
    check(digest(SCORES)==B["panel_sha"],"frozen")
    for key in ("ids","scene","fold","tag","success","label"):
        check(np.array_equal(data[key],b[key]),key)
    check((data["fold"]==D["fold"]).all(),"scope")
    cal = data["tag"]=="cal"
    check(not set(data["scene"][cal])&set(data["scene"][~cal]),"overlap")
    check(not set(data["ids"][data["tag"]=="wrong"])&set(data["ids"][data["tag"]=="normal"]),"repeated normal")
    stats = [verify_results(a,folder/"precheck.csv") for a,folder in [(data,OUT),(b,ART)]]
    matched_ranks(data)
    write(OUT/"verified.json",dict(source=signature("verify059.py"),checked=stats,rows=len(cal),
                                    small=digest(SCORES),arrangement=digest(ART/"scores.npz"),
                                    directions=digest(OUT/"directions.csv")))
    print("checked",stats,"input records",len(cal))


if __name__=="__main__":
    main()
