"""Score only the remaining chips in fold 2, reusing the original directions and chip scores."""
import time

import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from common052 import (P, R, TAGS, HERE, OUT, old, data, classifier, filename, load_result, setup,
                       require, signatures, fingerprint)
from response052 import Probe, Pace, capture
from fit052 import BASIS, load_fit
from score052 import read, score_batch

C = yaml.safe_load((HERE/"coverage.yaml").read_text("utf-8"))
ROLES = [*C["ordinary"], *TAGS]
KEYS = C["scores"]+C["reference"]
DEST = OUT/"coverage"
FILES = signatures("coverage.yaml","coverage052.py","response052.py","fit052.py","score052.py")


def identity(tag):
    return dict(tag=tag,source=FILES,weight=P["weight"],basis=data.digest(BASIS),
                previously_scored=data.digest(filename("held",tag)),fold=C["fold"])


def load(tag):
    return data.read_pack(DEST/(tag+".npz"),identity(tag))


def positions(ids, subset):
    d = {j:i for i,j in enumerate(ids)}
    require(len(d)==len(ids) and len(set(subset))==len(subset),"duplicate IDs")
    return np.array([d[j] for j in subset],dtype=int)


def data_for(tag,normal):
    x,ctx=old.inputs(tag,normal)
    ref=load_result(tag)
    use=ctx["fold"]==C["fold"]
    require(use.sum()==C["n"][tag],tag+" size")
    keys=("ids","scene","label","fold","success")
    for k in keys:
        np.testing.assert_array_equal(ctx[k],ref[k])
    if tag in TAGS:
        require(ctx["success"][use].sum()==C["success"][TAGS.index(tag)],tag+" positives")
    if tag=="external":
        keys=(*keys,"serial")
        np.testing.assert_array_equal(ctx["serial"],ref["serial"])
    out={k:ref[k][use] for k in (*keys,"a_pos_pred","b_raw_pred","ordered")}
    out["historical_pred"]=ref["pred"][use]
    batch=np.ascontiguousarray(x[use])
    require(batch.dtype==np.float32 and 0<=batch.min()<=batch.max()<=1,tag)
    return batch,out


def select(scores):
    a={k:scores[k] for k in ("pred","gap",*C["scores"]) if k!="kernel_all_random_share"}
    a["kernel_all_random_share"]=scores["kernel_all_random"]/scores["kernel_all_total"]
    return a


def join(old_ix,known,fresh):
    size=len(old_ix)+len(fresh["pred"])
    mask=np.zeros(size,dtype=bool)
    mask[old_ix]=True
    require(mask.sum()==len(old_ix),"repeated reference")
    results={"sampled":mask}
    for k,v in fresh.items():
        z=results[k]=np.empty(size,dtype=v.dtype)
        z[old_ix],z[~mask]=known[k],v
    return results


def complete(probe,params,pace,tag,normal):
    tick=time.perf_counter()
    path=DEST/(tag+".npz")
    x,info=data_for(tag,normal)
    saved=read("held",tag)
    ix=positions(info["ids"],saved["ids"])
    for k in info:
        np.testing.assert_array_equal(info[k][ix],saved[k])
    ref=data.read(filename("held",tag).with_suffix(".json"))
    require(fingerprint(x[ix])==ref["images"],"sampled chips")
    md=dict(identity(tag),images=fingerprint(x),n=len(x),reused=len(ix))
    if path.is_file() and path.with_suffix(".json").is_file():
        prior=data.read_pack(path,md)
        for k in info:
            np.testing.assert_array_equal(info[k],prior[k])
        print("verified",tag,flush=True)
        return
    take=np.ones(len(x),bool)
    take[ix]=False
    obs=capture(probe,x[take],pace)
    a=join(ix,select(saved),select(score_batch(obs,params)))
    require(all(np.all(np.isfinite(v)) for v in a.values()) and not set(a)&set(info),tag)
    a.update(info)
    changed=a["pred"]!=a["historical_pred"]
    data.store_pack(path,a,dict(md,elapsed=time.perf_counter()-tick,peak_C=pace.maximum,
                                changed=int(changed.sum()),changed_success=int((changed&a["success"]).sum())))
    print(tag,len(x),"existing",len(ix),"new",take.sum(),"prediction changes",changed.sum(),
          "among positives",(changed&a["success"]).sum(),flush=True)


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        setup()
        require(C["fold"]==old.P["held_fold"] and list(C["n"])==ROLES,"fold")
        normal=data.clean("normal")
        net,pace,params=Probe(classifier()),Pace(),load_fit()
        for tag in ROLES:
            complete(net,params,pace,tag,normal)
