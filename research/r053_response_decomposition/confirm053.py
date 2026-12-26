"""Evaluate the preselected contrast on all available fold 2 chips. Scores use no paired chip."""
import argparse
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml

from common053 import (P,R,M,OUT,HERE,TAGS,prev,setup,require,classifier,Probe,Pace,read,
                       data,identity,fingerprint,csv)
from factors053 import capture
from contrast053 import Q,basis,compute,passes,load as panels,path as panel_path,FILES
from coverage052 import C,ROLES,load as historical,positions,data_for,DEST as coverage

H=yaml.safe_load((HERE/"confirm.yaml").read_text("utf-8"))
DEST=OUT/"complete"
EXTRA=[*H["extra_controls"],*["q8_"+t for t in H["quantized"]]]
require(H["panels"]==ROLES and prev.old.P["held_fold"]==C["fold"],"panel")
require(Q["primary"]==H["primary"] and H["bootstrap"]==M["bootstrap"],"selection")
SOURCE=(*FILES,"confirm.yaml","confirm053.py","observe053.py","factors053.py")


def path(tag):
    return DEST/(tag+".npz")


def meta(tag):
    reuse=tag in ROLES
    original=tag.removeprefix("q8_")
    ref="normal" if tag in H["extra_controls"] else original
    return dict(identity(*SOURCE),tag=tag,fold=C["fold"],
                previous=data.digest(coverage/(ref+".npz")),
                panel=data.digest(panel_path(H["test"],tag)) if reuse else None)


def load(tag):
    return data.read_pack(path(tag),meta(tag))


def source(tag,normal):
    if tag in ROLES:
        chips,info=data_for(tag,normal)
        old=historical(tag)
        for k in info:
            np.testing.assert_array_equal(old[k],info[k])
        require(data.read((coverage/tag).with_suffix(".json"))["images"]==fingerprint(chips),tag)
        return chips,old
    ref="normal" if tag in H["extra_controls"] else tag.removeprefix("q8_")
    full,ctx=prev.old.inputs(tag,normal)
    refpack=prev.load_result(tag)
    use=ctx["fold"]==C["fold"]
    raw=historical(ref)
    for k in ("label","scene","success","ids","fold"):
        np.testing.assert_array_equal(ctx[k][use],raw[k])
        np.testing.assert_array_equal(refpack[k][use],raw[k])
    batch=np.ascontiguousarray(full[use])
    require(batch.dtype==np.float32 and 0<=batch.min()<=batch.max()<=1,"routine input")
    if tag.startswith("q8_"):
        np.testing.assert_array_equal(batch*255,np.rint(batch*255))
    fields=("ids","label","scene","success","fold","b_raw_pred","a_pos_pred","ordered")
    return batch,dict({k:refpack[k][use] for k in fields},historical_pred=refpack["pred"][use])


def combine(known,new,ids,ix):
    remain=np.ones(len(ids),bool)
    remain[ix]=False
    require(remain.sum()==len(new["z"]),"new records")
    if known is not None:
        np.testing.assert_array_equal(known["ids"],ids[ix])
    out={}
    for k,v in new.items():
        a=np.empty((len(ids),*v.shape[1:]),dtype=v.dtype)
        if len(ix):
            a[ix]=known[k]
        a[remain]=v
        out[k]=a
    return out


def grab(net,pace,normal,t,bases):
    tic=time.perf_counter()
    x,old=source(t,normal)
    src=dict(meta(t),images=fingerprint(x),n=len(x))
    dest=path(t)
    if dest.is_file() and dest.with_suffix(".json").is_file():
        a=data.read_pack(dest,src)
        for k in ("ids","scene","label","fold","historical_pred","success"):
            np.testing.assert_array_equal(a[k],old[k])
        print("verified",t,flush=True)
        return
    known=None
    ix=np.empty(0,dtype=int)
    if t in ROLES:
        known=panels(H["test"],t)
        ix=positions(old["ids"],known["ids"])
        require(old["sampled"].sum()==len(ix) and old["sampled"][ix].all(),"reuse")
    add=np.ones(len(x),bool)
    add[ix]=False
    z,j,_=capture(net,[x[add]],pace)
    values=combine(known,compute(z[0],j[0,0],bases),old["ids"],ix)
    pred=values["z"].argmax(1)
    gap=-np.diff(np.sort(values["z"],axis=1)[:,-2:],axis=1).ravel()
    def trace(k):
        return np.trace(values[k],axis1=1,axis2=2)
    share=trace("projected")/trace("gram")
    if known is not None:
        np.testing.assert_array_equal(pred,old["pred"])
        np.testing.assert_allclose(gap,old["gap"],rtol=1.e-7,atol=1.e-12)
        np.testing.assert_allclose(share,old["kernel_all_share"],rtol=2.e-5,atol=1.e-12)
    else:
        old.update(pred=pred,gap=gap,kernel_all_share=share)
    require(not set(values)&set(old),"duplicate fields")
    delta=pred!=old["historical_pred"]
    data.store_pack(dest,dict(**values,**old),
                    dict(src,reused=len(ix),new=int(add.sum()),elapsed=time.perf_counter()-tic,
                         peak_C=pace.maximum,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                         changed=int(delta.sum()),changed_success=int((delta&old["success"]).sum()),
                         max_relative_error=float(np.max(np.abs(share/old["kernel_all_share"]-1)))))
    print("saved",t,len(x),"reused",len(ix),"changes",delta.sum(),(delta&old["success"]).sum(),flush=True)


def main(tags):
    setup()
    require(bool(passes(csv("contrast/screen_summary").set_index("method"))[H["primary"]]),"gate")
    normal=data.clean("normal")
    net,pace=Probe(classifier()),Pace()
    bases=basis()
    for t in tags:
        grab(net,pace,normal,t,bases)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tags",nargs="*")
    chosen=p.parse_args().tags or [*ROLES,*EXTRA]
    require(set(chosen)<=set(ROLES+EXTRA),"roles")
    with threadpool_limits(R["cpu_threads"]):
        main(chosen)
