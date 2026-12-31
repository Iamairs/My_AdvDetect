"""Paired scene bootstrap. Recheck small method differences and sensitivity to 17° calibration."""
from pack86 import np, FOLDER, HERE, METHODS, base
from local86 import check, digest, write, OUT, S
from normal86 import V
from replay86 import collect,save
from intervals82 import estimates,resample


def weights(scene,n,seed):
    names,loc=np.unique(scene,return_inverse=True)
    rng=np.random.default_rng(seed)
    return rng.multinomial(len(names),np.ones(len(names))/len(names),size=n)[:,loc]


def bounds(v,x):
    lo,hi=np.percentile(x,[2.5,97.5])
    return dict(observed=v,low=lo,high=hi,draws=len(x))


def main():
    packs,cuts,limits=collect()
    core={k:v for k,v in packs.items() if k not in base.CONTROLS}
    names=V["probes"]
    compared={k:[] for k in names}
    with np.load(FOLDER/"normal_folds.npz",allow_pickle=False) as all_normal:
        scores,scenes=all_normal["values"],all_normal["scene"]
    with np.load(OUT/"cal17.npz",allow_pickle=False) as normal:
        src=normal["scene"]
    with np.load(FOLDER/"cal17.npz",allow_pickle=False) as normal:
        cal=normal["values"]
    check(not set(scenes)&set(src),"overlap")
    tests={"fold2":(core["normal"]["values"],core["normal"]["scene"]),"all_folds":(scores,scenes)}
    records={(g,k,rule):[] for g in tests for k in names for rule in ("frozen","recalibrated")}
    rng=np.random.default_rng(V["seed"])
    for offset in range(0,V["repeat"],V["chunk"]):
        n=min(V["chunk"],V["repeat"]-offset)
        sw=resample(core,n,int(rng.integers(2**31)))
        if offset==0:
            sw={k:np.vstack((np.ones_like(v[0]),v)) for k,v in sw.items()}
        w=weights(src,n,int(rng.integers(2**31)))
        tw={k:weights(s,n,int(rng.integers(2**31))) for k,(_,s) in tests.items()}
        for key in names:
            j=METHODS.index(key)
            compared[key].append(estimates(core,sw,j))
            order=np.argsort(cal[:,j])
            r=np.ceil((w.sum(1)+1)*(1-S["alpha"])).astype(int)
            idx=(np.cumsum(w[:,order],axis=1)<r[:,None]).sum(1)
            use=cal[order[idx],j]
            for g,(test,_) in tests.items():
                for rule,threshold in (("frozen",cuts[j]),("recalibrated",use[:,None])):
                    hit=test[None,:,j]>threshold
                    records[g,key,rule].append((tw[g]*hit).sum(1)/tw[g].sum(1))
    rows=[]
    for src,group in compared[names[0]][0]:
        scores={k:np.concatenate([r[src,group] for r in compared[k]]) for k in names}
        for a,b in [(k,"") for k in names]+[("neural","matrix"),("matrix","ridge"),("neural","ridge")]:
            x=scores[a]-(scores[b] if b else 0)
            rows.append(dict(source=src,conditions=group,method=a,subtract=b,**bounds(x[0],x[1:])))
            if group=="eight" or (a=="neural" and b=="matrix" and group=="six"):
                print(src,group,a,b,np.round([100*rows[-1][k] for k in ("observed","low","high")],3))
    normal=[]
    for (g,key,rule),seq in records.items():
        j=METHODS.index(key)
        y=tests[g][0][:,j]
        normal.append(dict(group=g,method=key,rule=rule,**bounds(np.mean(y>cuts[j]),np.concatenate(seq))))
        if g=="all_folds":
            print(g,key,rule,np.round([100*normal[-1][k] for k in ("observed","low","high")],3))
    save("scene_check.csv",rows)
    save("threshold_check.csv",normal)
    write(FOLDER/"uncertainty.json",dict(source=digest(FOLDER/"evaluation.json"),
          normal=digest(FOLDER/"normal_check.json"),code=digest(HERE/"uncertainty86.py"),
          files={k:digest(FOLDER/k) for k in ("scene_check.csv","threshold_check.csv")}))


if __name__=="__main__":
    main()
