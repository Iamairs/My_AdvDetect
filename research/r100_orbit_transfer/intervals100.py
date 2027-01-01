"""Paired uncertainty conditional on the fitted classifiers and calibration sample."""
from report100 import (P, HERE, OUT, DEST, MAIN, CONTROLS, TARGETS, Receiver, np, cuts, digest,
                       check, read, write, save, shared, read_scores, sub, scope)
import intervals88 as previous

# Use the same cluster resampling implementation, with the seed declared before r100.
# Rebinding the module parameter leaves the r088 configuration on disk and in S untouched.
previous.B = P["bootstrap"]
METHODS = MAIN+CONTROLS+("r088","scaled_one","flow_one")
DIFF = [
    ("flow_3","scaled_3"),("flow_21","scaled_21"),
    ("flow_held_3","scaled_held_3"),("flow_3","flow_held_3"),("scaled_3","scaled_held_3"),
    *((m+"_21",m+"_3") for m in ("scaled","flow")),
    *((m+"_3",m+"_one") for m in ("scaled","flow")),
    *((m,k) for m in MAIN for k in ("ordinary_md","r088"))
]


def interval(v):
    good = v[1:][np.isfinite(v[1:])]
    lo,hi = np.quantile(good,[.025,.975]) if len(good) else (None,None)
    return dict(value=v[0],low=lo,high=hi,valid_repeats=len(good))


def direct(r):
    jj = [r.keys.index(k) for k in METHODS]
    packs = {tag:dict(q,values=q["values"][:,jj]) for tag,q in r.direct.items()}
    z = previous.estimates(r.ds,packs,METHODS,r.fixed[jj])
    rows = []
    for (panel,method,metric),v in z.items():
        for minus in [""]+[b for a,b in DIFF if a==method]:
            diff = v-z[panel,minus,metric] if minus else v
            rows.append(dict(dataset=r.ds,target=r.name,panel=panel,method=method,minus=minus,
                             metric=metric,**interval(diff)))
            if metric=="tpr5" and panel=="three" and method=="flow_3" and minus in ("","scaled_3"):
                print(r.ds,r.name,minus or "flow",np.round([rows[-1][k]*100 for k in
                      ("value","low","high")],2),flush=True)
    return rows


def pair_transfer(r):
    """Match source successes to the receiver's own successes and resample both jointly."""
    rows = []
    tr = read_scores(r.ds,r.name,"transfer")
    tags = P["joint"][r.ds]
    clean = r.normal
    mass,idx = previous.weights(r.ds,{"normal":clean})
    scene = np.unique(clean["scene"])
    for m in MAIN:
        j = r.keys.index(m)
        neg = clean["values"][:,j]
        order = np.argsort(neg)
        sample = mass[:,idx["normal"][order]].cumsum(1,dtype=np.int32)
        n = sample[:,-1]
        quant = n-(n*P["score"]["alpha"]).astype(int)
        cutoff = neg[order][(sample < quant[:,None]).sum(1)]
        check(cutoff[0]==r.roc[j],"operating point")
        for src,items in tr.items():
            parts = []
            sizes = []
            for tag in tags:
                ids = set(items[tag]["ids"]) & set(r.direct[tag]["ids"])
                sizes.append(len(ids))
                if not ids:
                    continue
                a,b = sub(r.direct[tag],ids),sub(items[tag],ids)
                for k in ("ids","scene","label"):
                    np.testing.assert_array_equal(a[k],b[k])
                index = np.searchsorted(scene,a["scene"])
                np.testing.assert_array_equal(scene[index],a["scene"])
                vals = []
                for p in (a,b):
                    # Chunks keep the peak memory small on CPU during the table replay.
                    acc = []
                    for start in range(0,len(mass),previous.B["chunk"]):
                        sl = slice(start,start+previous.B["chunk"])
                        w = mass[sl][:,index]
                        match = p["values"][None,:,j]>cutoff[sl,None]
                        den = w.sum(1)
                        acc.append(np.divide((w*match).sum(1),den,out=np.full(len(w),np.nan),where=den>0))
                    vals.append(np.concatenate(acc))
                parts.append(vals)
            if len(parts)==len(tags):
                d,t = np.mean(np.array(parts),0)
                rows.append(dict(**r.index(src,m),panel="three",n=sum(sizes),direct=d[0],
                                 transfer=t[0],**interval(d-t)))
    return rows


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("direct","transfer"))
    phase = parser.parse_args().phase
    result = []
    for ds,names in TARGETS.items():
        for name in names:
            receiver = Receiver(ds,name,prior=phase=="direct")
            result.extend(direct(receiver) if phase=="direct" else pair_transfer(receiver))
    path = DEST/(phase+"_intervals.csv")
    save(path,result)
    write(path.with_suffix(".json"),dict(script=digest(HERE/"intervals100.py"),config=previous.B,
          resampling=digest(previous.HERE/"intervals88.py"),readers=digest(HERE/"report100.py"),
          sha=digest(path),data={d+"/"+m+"/"+k:digest(OUT/d/m/(k+".json"))
          for d in TARGETS for m in TARGETS[d]
          for k in (["direct"] if phase=="direct" else ["direct","transfer"])}))
