"""Record factorized responses. The single-image arrays contain no matched normal counterpart."""
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common053 import (P,K,R,M,OUT,TAGS,data,setup,read,source,Dataset,directions,require,
                       fingerprint,identity,Probe,Pace,classifier,keep)
from factors053 import capture, measure, dissect

PAIR=TAGS+P["paired_controls"]
ORDER=["normal","pgd_4_255","gaussian4","cw","deepfool","autoattack_8_255",
       "fgsm_4_255","fgsm_8_255","speckle","autoattack_4_255","pgd_8_255","brightness","external"]
FILES=("factors053.py","observe053.py")
require(set(ORDER)==set(PAIR+["normal","external"]),"roles")


def path(split,tag):
    return OUT/"raw"/split/(tag+".npz")


def basic(split,tag):
    return dict(identity(*FILES),split=split,tag=tag)


def load(split,tag="normal"):
    return data.read_pack(path(split,tag),basic(split,tag))


def pair_path(tag):
    return OUT/"paired"/(tag+".npz")


def pair_binding(tag):
    return dict(basic("screen",tag),clean=data.digest(path("screen","normal")),
                target=data.digest(path("screen",tag)))


def load_pair(tag):
    return data.read_pack(pair_path(tag),pair_binding(tag))


def check(z,j,v,ref):
    np.testing.assert_array_equal(z.argmax(1),ref["pred"])
    x=measure(j,v.astype(float))
    for a,b in (("total","kernel_all_total"),("selected","kernel_all_flat"),("share","kernel_all_share")):
        np.testing.assert_allclose(x[a],ref[b],rtol=2e-5,atol=1e-12,err_msg=b)
    return float(np.max(abs(x["share"]/ref["kernel_all_share"]-1)))


def run(split,tags,do_pairs=True):
    setup()
    v=directions()
    probe,pace=Probe(classifier()),Pace()
    dataset=Dataset(split) if split not in ("fit","dev") else None
    for tag in tags:
        dest=path(split,tag)
        paired=split=="screen" and tag in PAIR and do_pairs
        if split in ("fit","dev"):
            x,y,s=source(split)
            info=dict(label=y,scene=s)
        else:
            x,ctx=dataset.get(tag)
            info={k:ctx[k] for k in ("ids","label","success","scene","fold")}
            if tag=="external":
                info["serial"]=ctx["serial"]
        meta=dict(basic(split,tag),images=fingerprint(x))
        existing=dest.exists() and dest.with_suffix(".json").exists()
        if existing:
            prev=data.read_pack(dest,meta)
            for k in info:
                np.testing.assert_array_equal(info[k],prev[k])
            if not paired or (pair_path(tag).exists() and pair_path(tag).with_suffix(".json").exists()):
                if paired:
                    load_pair(tag)
                print("verified",split,tag,flush=True)
                continue
        batches=[x]
        if paired:
            normal,base=dataset.get("normal")
            for k in ("ids","scene","label","fold"):
                np.testing.assert_array_equal(info[k],base[k])
            batches=[normal,x]
        tic=time.perf_counter()
        z,j,norm=capture(probe,batches,pace)
        err=0.0 if split=="fit" else check(z[-1],j[-1,-1],v,read(split,tag))
        record=dict(z=z[-1],j=j[-1,-1],norm=norm[-1])
        if existing:
            for k in record:
                np.testing.assert_allclose(record[k],prev[k],atol=1e-8,rtol=2e-6)
        else:
            data.store_pack(dest,dict(record,**info),
                            dict(meta,n=len(x),peak_C=pace.maximum,elapsed=time.perf_counter()-tic,
                                 gpu_MiB=torch.cuda.max_memory_allocated()/2**20,share_error=err))
        print("recorded",split,tag,"error",format(err,".3g"),flush=True)
        if not paired:
            continue
        orig=load(split)
        np.testing.assert_allclose(orig["j"],j[0,0],atol=1e-8,rtol=2e-6)
        parts=dissect(j,v,K["channels"])
        data.store_pack(pair_path(tag),parts,pair_binding(tag))
        valid=keep(tag,info)
        print("decomposition",tag,int(valid.sum()),
              {key:round(float(np.exp(parts["share_"+key][valid].mean())),4)
               for key in ("forward","downstream","delta","interaction")},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=["screen","held","fit","calibration","dev"])
    ap.add_argument("tags",nargs="*")
    args=ap.parse_args()
    default={"screen":ORDER,"held":P["ordinary"]+TAGS}
    available=default.get(args.split,["normal"])
    tags=args.tags or available
    require(set(tags)<=set(available),"tag")
    if args.split=="screen" and "normal" not in tags and not path("screen","normal").exists():
        tags.insert(0,"normal")
    with threadpool_limits(R["cpu_threads"]):
        run(args.split,tags)
