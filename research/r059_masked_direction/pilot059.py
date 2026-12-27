"""One small scene-limited diagnostic, using read-only nonadaptive benchmark images."""
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from core059 import (
    N, D, Q, P, OUT, DEV, INFO, setup, check, hash_array, load_group, digest, signature, validate,
    groups, hidden, haar, obscure, features, block_rows, estimate, linear_features,
    source, checked_model, paced, auc, threshold, scan, read, write,
)
from train059 import reload, META

METHODS = ["centered","raw","linear","shuffled","local_mse","margin","blind_gap"]
SCORES = OUT/"small.npz"


def one_per_scene(a, scenes, rng, allowed=None):
    keep = np.ones(len(a["ids"]),bool) if allowed is None else allowed
    return np.array([rng.choice(np.flatnonzero((a["scene"]==s)&keep)) for s in scenes])


def index(a, ids):
    lookup = {v:i for i,v in enumerate(a["ids"])}
    check(len(lookup)==len(a["ids"]), "nonunique")
    return np.array([lookup[v] for v in ids], dtype=int)


def block(x, records, indices, success=None):
    sub = {k:records[k][indices].copy() for k in ("ids","scene","label","fold")}
    check((sub["fold"]==D["fold"]).all(),"only pilot scenes allowed")
    y = np.ascontiguousarray(x[indices])
    validate(y)
    sub["success"] = (np.ones(len(indices),bool) if success is None else success[indices].copy())
    return y, sub


@torch.no_grad()
def panel(net, d, pace):
    normal = d.clean("normal")
    _, a = load_group(d,normal,"normal")
    rng = np.random.default_rng(D["seed"])
    fold = a["fold"] == D["fold"]
    check(np.array_equal(a["ids"],np.arange(len(normal))),"normal")
    eligible = fold.copy()
    for t in D["historical"]:
        eligible &= np.isin(a["ids"],d.subset(P["model"],t)["ids"])
    scenes = rng.permutation(np.unique(a["scene"][eligible]))
    c, n = D["cal"], D["check"]
    check(len(scenes)>=c+n,"not enough scenes")
    cal, check_s = scenes[:c],scenes[c:c+n]
    idx = one_per_scene(a,check_s,rng,eligible)
    data = dict(cal=block(normal,a,one_per_scene(a,cal,rng)),
                normal=block(normal,a,idx))
    wrong = np.flatnonzero(fold & ~np.isin(a["scene"],cal) & (a["pred"]!=a["label"]))
    if len(wrong):
        data["wrong"] = block(normal,a,rng.permutation(wrong)[:D["max_wrong"]])
    for key in [*D["historical"],*D["controls"]]:
        x, rec = load_group(d,normal,key)
        j = one_per_scene(rec,check_s,rng) if key=="external" else index(rec,idx)
        data[key] = block(x,rec,j,rec["success"] if key in D["historical"] else None)
        check(np.array_equal(data[key][1]["scene"],check_s),key)
        del x
    # For a single historical transfer slice use the source's archived successes.
    name, tag = D["source"], D["other"]
    x = d.cached(name,tag,normal)
    ref = d.subset(name,tag)
    ids = ref["ids"]
    check(np.array_equal(ref["scene"],a["scene"][ids]),"transfer scene")
    check(np.array_equal(ref["label"],a["label"][ids]),"transfer label")
    select = np.flatnonzero((ref["fold"]==D["fold"]) & ~np.isin(ref["scene"],cal)
                             & ref["success"] & (a["pred"][ids]==ref["label"]))
    use = []
    for chunk in np.array_split(rng.permutation(select),max(1,int(np.ceil(len(select)/Q["batch"])))):
        with paced(pace):
            z = net(torch.from_numpy(np.array(x[chunk])).to(DEV)).cpu().numpy()
        for i in chunk[z.argmax(1)!=ref["label"][chunk]]:
            if ref["scene"][i] not in {ref["scene"][j] for j in use}:
                use.append(i)
        if len(use)>=D["transfer"]:
            break
    if len(use):
        data["transfer"] = block(x,ref,np.array(use[:D["transfer"]]))
    for tag, (_, r) in data.items():
        if tag!="cal":
            check(not set(r["scene"]) & set(cal),"overlap")
    return data


def response(net, observed, mask):
    """Derivatives at the tied observation only. No gradient is applied to any image."""
    u = observed.detach().requires_grad_(True)
    z = net(u)
    grads = []
    for c in range(z.size(1)):
        g, = torch.autograd.grad(z[:,c].sum(),u,retain_graph=c+1<z.size(1))
        grads.append(block_rows(haar(g),mask))
    v = torch.stack(grads,1)
    i,j = torch.triu_indices(z.size(1),z.size(1),offset=1,device=z.device)
    query = F.normalize(v[:,i]-v[:,j],dim=-1,eps=Q["eps"])
    return z.detach(),query


def pool(v):
    total = v.double().sum(1)
    energy = v.double().square().sum(1)
    by_pair = total/energy.clamp_min(Q["eps"]).sqrt()
    return by_pair.abs().max(1).values, by_pair


def gap(z):
    top = z.topk(2,1).values
    return top[:,1]-top[:,0]


def quantities(target, directions, coeff, linear):
    actual = (directions*target[:,None,:]).sum(2).sign()
    expected = estimate(coeff,directions)
    simple = (directions*linear[:,None,:]).sum(2).clamp(-1,1)
    return dict(raw=actual, centered=actual-expected, linear=actual-simple)


def measure(x, net, learner, linear, pace, order):
    m, g = len(x),N["groups"]
    with torch.no_grad(), paced(pace):
        z = net(x)
    values = dict(margin=gap(z),pred=z.argmax(1))
    observations, masked = {},[]
    pattern = groups(DEV)
    for k in range(g):
        with paced(pace):
            mask = hidden(torch.full((m,),k,device=DEV),pattern)
            tie = obscure(x,mask)
            ctx = features(tie,mask)
            logits, directions = response(net,tie,mask)
            masked.append(logits)
            coeff = block_rows(learner(ctx),mask)
            simple = linear_features(ctx,mask)@linear
            target = block_rows(haar(x),mask)
            obs = quantities(target,directions,coeff,simple)
            scrambled = directions.view(m,-1,directions.shape[1],3)[:,order].reshape_as(directions)
            obs["shuffled"] = quantities(target,scrambled,coeff,simple)["centered"]
            for key,v in obs.items():
                observations.setdefault(key,[]).append(v.view(m,-1,v.shape[-1]))
    for key,chunks in observations.items():
        votes = torch.cat(chunks,1)
        values[key],values["pair_"+key] = pool(votes)
        if key=="centered":
            values["local_mse"]=votes.square().mean((1,2))
    values["blind_gap"]=gap(torch.stack(masked).mean(0))
    return {k:v.detach().cpu().numpy() for k,v in values.items()}


def process(panel, net, model, linear, pace):
    order = np.random.default_rng(Q["seed"]).permutation(N["grid"]**2//N["groups"])
    order = torch.from_numpy(order).to(DEV)
    all_rows, identity = [], {}
    for tag,(x,rec) in panel.items():
        start = time.perf_counter()
        responses = [measure(t.to(DEV), net,model,linear,pace,order)
                     for t in torch.from_numpy(x).split(Q["batch"])]
        merged = {k:np.concatenate([v[k] for v in responses]) for k in responses[0]}
        check(all(np.isfinite(v).all() for v in merged.values()),tag)
        rows = dict(**rec,**merged,tag=np.full(len(x),tag))
        if tag in Q["order"]:
            rows["success"] &= rows["pred"]!=rows["label"]
        identity[tag] = dict(n=len(x), nscenes=len(set(rec["scene"])), pixels=hash_array(x),
                             used=int(rows["success"].sum()), ids=rec["ids"].tolist())
        all_rows.append(rows)
        print(tag,len(x),rows["success"].sum(),round(time.perf_counter()-start,1),"s",pace.maximum,flush=True)
    return {k:np.concatenate([r[k] for r in all_rows]) for k in all_rows[0]},identity


def report(rows):
    t, use = rows["tag"],rows["success"]
    cal, ordinary = t=="cal", t=="normal"
    records = []
    for method in METHODS:
        scores = rows[method]
        for rule,cut in [("development",threshold(scores[cal],Q["alpha"])),("same_count",scan(scores[ordinary],Q["alpha"]))]:
            for tag in np.unique(t):
                mask = (t==tag)&use
                if not mask.any():
                    continue
                n, hit = mask.sum(),(scores[mask]>cut).sum()
                record = dict(method=method, rule=rule, cutoff=cut, tag=tag, k=hit, n=n, rate=hit/n)
                if tag in Q["order"]:
                    record["auc"] = auc(scores[mask],scores[ordinary])
                records.append(record)
    df=pd.DataFrame(records)
    for rule in df.rule.unique():
        part = df[df.rule==rule]
        print(rule,part.pivot(index="method",columns="tag",values="k").to_string())
    print("auc",df[df.rule=="development"].dropna().pivot(index="method",columns="tag",values="auc").round(3))
    return df


def main():
    setup()
    stats=read(META)["dev_stats"]
    check(stats["network"]["mse"] <= (1-Q["gates"]["mse_improvement"])*stats["zero"]["mse"],"stop")
    d,net = source(),checked_model()
    pace = d.Pace()
    model, linear = reload()
    data = panel(net,d,pace)
    print("pilot only", {k: len(x) for k,(x,_) in data.items()},flush=True)
    obs, identity = process(data,net,model,linear,pace)
    d.store_pack(SCORES,obs,dict(identity=identity,source=signature("pilot059.py","train059.py"),
                                 fit=digest(META),peak=pace.maximum,weight=INFO["weight"],dataset=INFO["digest"]))
    table = report(d.read_pack(SCORES))
    table.to_csv(OUT/"precheck.csv",encoding="utf-8",index=False)


if __name__=="__main__":
    main()
