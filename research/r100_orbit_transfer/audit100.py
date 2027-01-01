"""Check sample IDs, historical scores and reported rates independently from the tables."""
import csv
import math
from base100 import orbit
from report100 import (P, H, HERE, OUT, DEST, sub, flip, Receiver, TARGETS, np, digest, read, write,
                       save, check, read_scores, cuts, scope, source, group_key, stamp)
from scipy.stats import rankdata


def records(key):
    name = DEST/(key+".csv")
    with name.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def review_files():
    meta = read(DEST/"report.json")
    check(meta["stamp"]==stamp() and meta["script"]==digest(HERE/"report100.py"),"tables")
    check(meta["r088"]==digest(source.HERE/"report88.py"),"reference")
    for f,sha in meta["tables"].items():
        check(digest(DEST/(f+".csv"))==sha,f)
    for task in ("direct","transfer"):
        registry = read(DEST/(task+"_intervals.json"))
        check(registry["sha"]==digest(DEST/(task+"_intervals.csv")),"interval file")
        check(registry["script"]==digest(HERE/"intervals100.py") and registry["readers"]==meta["script"],
              "interval script")
        check(registry["config"]==P["bootstrap"] and
              registry["resampling"]==digest(source.HERE/"intervals88.py"),"resampling")
        for key,sha in registry["data"].items():
            check(meta["inputs"][key]==sha,key)
    for key,sha in meta["inputs"].items():
        check(digest(OUT/(key+".json"))==sha,key)


def verify_group(r,src,tag,p,old,summary):
    y = p["values"]
    nb = len(y)
    if src==r.name:
        size = len(r.keys)
    else:
        size = len(r.keys)-1  # no r088 detector on transfers
    check(y.shape==(nb,size),"scores")
    neg = r.normal["values"][:,:size]
    n = len(neg)
    idx = n-1-n//20
    line = np.partition(neg,idx,axis=0)[idx]
    np.testing.assert_array_equal(line,r.roc[:size])
    # Verify successful source and receiver, not the correctness of the manipulated views.
    ix = np.searchsorted(r.normal["ids"],p["ids"])
    for k in ("ids","scene","label"):
        np.testing.assert_array_equal(r.normal[k][ix],p[k])
    check(np.all(p["label"]!=p["pred"]) and np.all(p["label"]!=p["archived"]),"success")
    check(np.all(r.normal["pred"][ix]==p["label"]) and np.all(r.normal["archived"][ix]==p["label"]),
          "clean receiver")
    old_idx = np.isin(old["ids"],p["ids"])
    for k in ("ids","scene","label","archived"):
        np.testing.assert_array_equal(old[k][old_idx],p[k])
    for mode in H["modes"]:
        for k in (3,21):
            choices = p[mode+"_choices"]
            vec = choices[:,[0,-1]] if k==3 else choices
            switch = (vec!=p["pred"][:,None]).mean(1)
            np.testing.assert_allclose(switch,y[:,r.keys.index(mode+"_switch_"+str(k))],atol=1.e-6)
    if nb:
        # Independent Mann-Whitney ranks, including half credit for ties.
        rank = rankdata(np.vstack([neg,y]),axis=0,method="average")[n:]
        area = (rank.sum(0)-nb*(nb+1)/2)/(nb*n)
    for j,m in enumerate(r.keys[:size]):
        t = summary[r.ds,r.name,src,tag,m]
        check(int(t["n"])==nb,"sample count")
        if not nb:
            check(not any(t[k] for k in ("auc","tpr5","tpr")),"empty group")
            continue
        a = (y[:,j]>line[j]).sum()
        b = (y[:,j]>r.fixed[j]).sum()
        check(a==int(t["tp5"]) and b==int(t["tp"]),"positive counts")
        refs = [area[j],a/nb,b/nb,(neg[:,j]>line[j]).sum()/n,(neg[:,j]>r.fixed[j]).sum()/n]
        np.testing.assert_allclose(refs,[float(t[k]) for k in ("auc","tpr5","tpr","fpr5","fpr")],
                                   rtol=0,atol=1.e-12)


def prior_99(r,trans):
    rows = []
    union = {**r.direct,**{group_key(r.name,s,t):p for s,g in trans.items() for t,p in g.items()}}
    for mode,dest in (("flow",orbit.OUT),("scaled",orbit.OUT/"无网络消融")):
        lock = read(dest/"lock.json")
        registry = read(dest/"evaluation.json")
        check(digest(dest/"lock.json")==registry["lock"],"historical lock")
        for tag,info in registry["groups"].items():
            if tag not in union:
                continue
            p = union[tag]
            file = dest/"scores"/(tag+".npz")
            check(digest(file)==info["sha"],"historical file")
            with np.load(file,allow_pickle=False) as earlier:
                q = dict(earlier)
            ids,ia,ib = np.intersect1d(p["ids"],q["ids"],return_indices=True)
            for k in ("label","scene"):
                np.testing.assert_array_equal(p[k][ia],q[k][ib])
            views = q["choices" if mode=="flow" else "scaled_pred"][ib]
            if tag=="normal":
                earlier_line = cuts(q["values"])
            for k in ("3","21"):
                m = mode+"_"+k
                i,j = r.keys.index(m),lock["methods"].index("deviation_"+k if mode=="flow" else m)
                a,b = p["values"][ia,i],q["values"][ib,j]
                rows.append(dict(condition=tag,method=m,current=len(p["ids"]),prior=len(q["ids"]),
                    both=len(ids),pred_diff=(p["pred"][ia]!=q["pred"][ib]).sum(),
                    views_diff=(views[:,1:]!=p[mode+"_choices"][ia]).sum(),
                    correlation=np.corrcoef(a,b)[0,1],median_abs=np.median(abs(a-b)),
                    fixed_diff=((a>r.fixed[i])!=(b>lock["cuts"][j])).sum(),
                    roc_diff=((a>r.roc[i])!=(b>earlier_line[j])).sum()))
    return rows

def history(r,src,tag,ids,labels):
    """r088 saved these pixels for one source on the common three conditions."""
    if src!="resnet18" or tag not in P["joint"][r.ds]:
        return {}
    dest = source.OUT/"fixed_source"
    manifest = read(dest/"results.json")
    key = "/".join((r.ds,r.name,tag))
    meta = dest/(key+".json")
    file = dest/(key+".npz")
    check(digest(meta)==manifest["files"][key],"historical transfer")
    info = read(meta)
    link = info["link"]
    check(digest(file)==info["sha"] and link["frozen"]==P["bindings"]["statistics"],"r088 pixels")
    check(link["input"]==read(source.OUT/r.ds/src/"evaluation.json")["groups"][tag]["sha"],"old source")
    check(link["direct"]==digest(source.OUT/r.ds/r.name/"evaluation.json"),"old receiver")
    for script,sha in link["code"].items():
        check(digest(source.HERE/script)==sha,"r088 transfer reader")
    with np.load(file,allow_pickle=False) as f:
        earlier = sub(dict(f),ids)
    # Only compare where both evaluations say the original model made a mistake.
    valid = earlier["views"][:,0]!=labels
    alarm = earlier["values"][:,0]>r.roc[r.keys.index("r088")]
    return dict(r088_n=valid.sum(),r088_tp5=alarm[valid].sum())


def matched_responses(r,origin,tag,moved):
    """Keep the same IDs for the direct input, transferred input and original clean image."""
    ids = set(moved["ids"]) & set(r.direct[tag]["ids"])
    if not ids:
        return []
    packs = [sub(p,ids) for p in (origin.direct[tag],moved,r.direct[tag],r.normal)]
    for p in packs[1:]:
        np.testing.assert_array_equal(packs[0]["ids"],p["ids"])
        np.testing.assert_array_equal(packs[0]["label"],p["label"])
    prior = history(r,origin.name,tag,ids,packs[0]["label"])
    rows = []
    for mode in H["modes"]:
        m = mode+"_3"
        common = np.logical_and.reduce([~flip(p,m) for p in packs[:3]])
        row = dict(**r.index(origin.name,m),condition=tag,n=len(ids),stable=common.sum())
        for key,net,p in zip(("on_source","transfer","direct","normal"),(origin,r,r,r),packs):
            j = net.keys.index(m)
            x = p["values"][:,j]
            alarm = x>net.roc[j]
            row.update({key+"_tp5":alarm.sum(),key+"_stable_tp5":alarm[common].sum(),
                        key+"_relative":np.median(x)/net.roc[j],
                        **{key+"_"+field:np.median(p[mode+"_"+field]) for field in ("energy","cos","rms")}})
        rows.append(dict(row,r088_n=prior.get("r088_n"),r088_tp5=prior.get("r088_tp5")))
    return rows


def aggregate_rates(items):
    macro = {(r["dataset"],r["target"],r["source"],r["method"],r["panel"]):r
             for r in records("summary")}
    for (ds,target,src,m,panel),v in macro.items():
        which = {"three":P["joint"][ds],"six":P["transfer"][ds],
                 "eight":scope(ds)["conditions"]}[panel]
        rows = [items[ds,target,src,tag,m] for tag in which]
        for k in ("n","tp","tp5","quiet","quiet_tp5","stable","stable_tp5"):
            if v[k]!="":
                check(int(v[k])==sum(int(t[k]) for t in rows),"total")
        complete = all(int(t["n"]) for t in rows)
        check((v["complete"]=="True")==complete,"macro coverage")
        for k in ("tpr5","fpr5","auc","tpr","fpr"):
            if complete:
                check(abs(float(v[k])-sum(float(t[k]) for t in rows)/len(rows))<1.e-12,"macro")
            else:
                check(v[k]=="","undefined macro")
    for v in records("direct_intervals"):
        prefix = (v["dataset"],v["target"],v["target"])
        score = lambda m:float(macro[prefix+(m,v["panel"])][v["metric"]])
        d = score(v["method"])-(score(v["minus"]) if v["minus"] else 0.)
        check(abs(d-float(v["value"]))<1.e-12 and int(v["valid_repeats"])==P["bootstrap"]["repeats"],"CI")
    matched = records("paired_inputs")
    for r in records("transfer_intervals"):
        panel = [v for v in matched if all(r[k]==v[k] for k in ("dataset","target","source","method"))
                 and v["condition"] in P["joint"][r["dataset"]]]
        check(len(panel)==3 and sum(int(v["n"]) for v in panel)==int(r["n"]),"paired count")
        for key in ("direct","transfer"):
            ref = np.mean([int(v[key])/int(v["n"]) for v in panel])
            check(abs(ref-float(r[key]))<1.e-12,"paired point estimate")
    return len(macro)


def run():
    review_files()
    rows = records("conditions")
    items = {(r["dataset"],r["target"],r["source"],r["condition"],r["method"]):r for r in rows}
    check(len(items)==len(rows),"duplicate metrics")
    nmacro = aggregate_rates(items)
    audit,responses = [],[]
    for ds,names in TARGETS.items():
        bank = {name:Receiver(ds,name) for name in names}
        for name,r in bank.items():
            with np.load(OUT/ds/name/"source.npz",allow_pickle=False) as c:
                v = c["values"]
                k = math.ceil(.95*(len(v)+1))-1
                np.testing.assert_array_equal(np.partition(v,k,axis=0)[k],r.fixed[:-1])
                check(len(set(c["ids"]))==len(v),"calibration IDs")
                if ds=="mstar":
                    check(not (set(c["scene"]) & set(r.normal["scene"])),"scene split")
            groups = read_scores(ds,name,"transfer")
            if (ds,name)==("mstar","resnet18"):
                prior = prior_99(r,groups)
                save(DEST/"r099.csv",prior)
            for src,group in {name:r.direct,**groups}.items():
                for tag,p in group.items():
                    if tag in ("normal","external"):
                        continue
                    verify_group(r,src,tag,p,bank[src].direct[tag],items)
                    if src!=name:
                        responses.extend(matched_responses(r,bank[src],tag,p))
                attacks = [k for k in group if k not in ("normal","external")]
                audit.append(dict(dataset=ds,target=name,source=src,conditions=len(attacks),
                         instances=sum(len(group[k]["ids"]) for k in attacks),
                         distinct=len(set.union(*(set(group[k]["ids"]) for k in attacks)))))
    save(DEST/"coverage.csv",audit)
    save(DEST/"matched_responses.csv",responses)
    msg = dict(tables=len(items),aggregates=nmacro,conditions=sum(r["conditions"] for r in audit),
               pairs=len(audit),observations=sum(r["instances"] for r in audit),
               common_r099=sum(r["both"] for r in prior if r["method"]=="scaled_3"),
               historical_fp_tp_differences={k:int(sum(v[k] for v in prior)) for k in ("fixed_diff","roc_diff")},
               files={f:digest(DEST/f) for f in ("report.json","direct_intervals.json","transfer_intervals.json",
                                                  "r099.csv","coverage.csv","matched_responses.csv")},code=digest(HERE/"audit100.py"))
    print({k:v for k,v in msg.items() if k not in ("files","code")})
    write(DEST/"audit.json",msg)


if __name__=="__main__":
    run()
