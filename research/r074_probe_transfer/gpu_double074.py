"""对直接评价中重放改判的少量输入，独立复核 GPU 双精度分类。没有阈值更新。"""
import argparse

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import S, TARGETS, OUT, check, stamp, digest, signatures, write, read, hash_array, b
from gpu074 import Pace, runtime
from base074 import DEV, classifier, paced
from metrics074 import ev, REPORT, save

DEST=OUT/"gpu_boundary"


@torch.inference_mode()
def investigate(target):
    b.setup()
    d,raw,lock=ev.bind(runtime())
    specs={}
    for tag in S["conditions"]:
        meta=ev.path(target,tag).with_suffix(".json")
        check(meta.exists(),("unfinished",target,tag))
        specs[tag]=ev.verified(target,tag,lock)
    code=signatures("gpu_double074.py")
    path=DEST/(target+".json")
    if path.exists():
        obj=read(path)
        check(obj["freeze"]==lock and obj["files"]==specs and obj["code"]==code,"changed reference")
        return obj["rows"]
    pace=Pace(d)
    net=None
    rows=[]
    base=ev.normal(target)
    for tag in S["conditions"]:
        record=read(ev.path(target,tag).with_suffix(".json"))
        if not record["recovered_on_replay"]:
            continue
        x,g,_,old=ev.inputs(target,tag,d,raw,base,None,pace)
        seen=0
        for p in sorted((ev.DEST/"segments"/target/tag).glob("*.npz")):
            info=read(p.with_suffix(".json"))
            start,n=info["start"],info["n"]
            stop=start+n
            check(info["freeze"]==lock and digest(p)==info["sha256"],"unverified segment")
            check(hash_array(x[start:stop])==info["pixels"],"different reloaded pixels")
            with np.load(p,allow_pickle=False) as f:
                stored=f["z"]
                device=f["cuda"]
            pick=np.flatnonzero(np.isin(g["ids"][start:stop],record["removed_ids"]))
            if not len(pick):
                continue
            seen+=len(pick)
            logits=[]
            for a in torch.from_numpy(x[start+pick]).split(2):
                with paced(pace):
                    if net is None:
                        net=classifier(target).double()
                    logits.append(net(a.to(DEV,dtype=torch.double)).cpu().numpy())
            values=np.concatenate(logits)
            for j,w in zip(pick,values,strict=True):
                k=start+j
                y=int(g["label"][k])
                z=stored[j]
                check(int(old[k])!=y and int(z.argmax())==y,"not a changed example")
                gap=lambda a:float(a[y]-np.delete(a,y).max())
                rows.append(dict(target=target,tag=tag,image_id=int(g["ids"][k]),fold=int(g["fold"][k]),
                           label=y,old=int(old[k]),single=int(z.argmax()),double=int(w.argmax()),cuda=int(device[j]),
                           gap_single=gap(z),gap_double=gap(w),error=float(np.max(np.abs(w-z)))))
        check(seen==record["recovered_on_replay"],"removed IDs")
    write(path,dict(target=target,freeze=lock,code=code,files=specs,at=stamp(),
              rows=rows,peak=pace.maximum,seconds_cooling=pace.rest))
    return rows


def main(target):
    subset=[target] if target else list(TARGETS)
    result=[]
    for t in subset:
        obs=investigate(t)
        for tag in S["conditions"]:
            for scope in ("main","pilot"):
                g=[a for a in obs if a["tag"]==tag and (a["fold"]>0)==(scope=="main")]
                if g:
                    print(stamp(),t,scope,tag,len(g),"double-correct",sum(r["label"]==r["double"] for r in g),
                          "max-logit-error",max(r["error"] for r in g),"min-margin",min(r["gap_double"] for r in g),
                          "max-margin",max(r["gap_double"] for r in g),flush=True)
        result.extend(obs)
    if not target:
        lock=ev.complete()
        if result:
            save("boundary_double",result)
        previous=read(OUT/"boundary"/"vgg19.json")
        check(previous["code"]==signatures("double074.py") and
              previous["freeze"]==digest(ev.LOCK),"previous audit")
        pair={(r["tag"],r["image_id"]):r["double"] for r in previous["rows"]}
        check(len(pair)==sum(r["target"]=="vgg19" for r in result),"double samples")
        changed=sum(pair[r["tag"],r["image_id"]]!=r["double"] for r in result if r["target"]=="vgg19")
        print("VGG19 double CPU record vs GPU double checks",len(pair),changed)
        write(REPORT/"double.json",dict(at=stamp(),evaluation=lock,
             n=len(result),device=DEV,changed_on_gpu=changed,code=signatures("gpu_double074.py"),correct=sum(r["double"]==r["label"] for r in result)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--target",choices=TARGETS)
    with threadpool_limits(b.R["threads"]):
        main(p.parse_args().target)
