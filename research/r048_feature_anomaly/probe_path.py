"""Test Gaussian conditional residuals, while including each component and their joint distribution."""
import numpy as np
from threadpoolctl import threadpool_limits
from base048 import OUT,TAGS,require,data,hashes
from geometry048 import gaussian,distances,centered
from path048 import load,Q
from pilot import pilot

S=hashes("path.yaml","path048.py","geometry048.py","probe_path.py")


def components():
    single=["stage"+str(j) for j in Q["stages"]]+["b_sqrt","b_sq","logits"]
    for prefix in Q["blocks"]:
        for k in Q["channels"]:
            single.append(prefix+"_"+k)
    return single


def distances_to_all(x,y,z):
    model=gaussian(x,y)
    return distances(centered(z,model),model["means"],model["prec"])


def slices(items):
    start=0
    for k,a in items.items():
        n=len(a["pred"])
        yield k,slice(start,start+n)
        start+=n


def run():
    fit=load("fit")
    items={k:load(k) for k in ("normal",*TAGS)}
    y=fit["label"]
    keys=components()
    x={k:np.concatenate([v[k] for v in items.values()]) for k in keys}
    cls=np.concatenate([v["pred"] for v in items.values()])
    i=np.arange(len(cls))
    ds={k:distances_to_all(fit[k],y,x[k]) for k in keys}
    scores={k:v.min(1) for k,v in ds.items()}
    scores.update({k+"_pred":v[i,cls] for k,v in ds.items()})
    for block in Q["blocks"]:
        for title,(first,second) in Q["pairs"].items():
            k,j=block+"_"+first,block+"_"+second
            joint=distances_to_all(np.column_stack([fit[k],fit[j]]),y,np.column_stack([x[k],x[j]]))
            conditional=joint-ds[j]
            require(conditional.min()>-1e-8, "Schur complement")
            name=block+"_"+title
            scores[name]=conditional.min(1)
            scores[name+"_pred"]=conditional[i,cls]
            if first=="pos" and second=="neg":
                scores[block+"_joint"]=joint.min(1)
                scores[block+"_joint_pred"]=joint[i,cls]
                scores[block+"_independent"]=(ds[k]+ds[j]).min(1)
    small={}
    for k,sl in slices(items):
        meta={a:z for a,z in items[k].items() if z.ndim==1}
        small[k]={**meta,**{j:v[sl] for j,v in scores.items()}}
        data.store_pack(OUT/"path_scores"/(k+".npz"),small[k],dict(source=S))
    pilot(lambda tag:small[tag],list(scores),name="pilot_path")


if __name__=="__main__":
    with threadpool_limits(3):
        run()
