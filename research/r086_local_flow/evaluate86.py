"""Read only existing images and exactly the frozen r085 identifiers."""
import time

from local86 import (prev, base, prior, P, C, OUT, HERE, np, read, write, check, digest, Detector, SCORES)
from calibrate86 import verified, crosscheck
from report85 import collect as originals
from base057 import load_group, hash_array
from local86 import encode, DEVICE, torch, frozen
from score85 import SCORES as N85, score as score85
from evaluate82 import transfer, transfer_manifest

FIELDS=("ids","label","pred","scene")
DEST=OUT/"scores"


def pixels(tag,rows,d,normal,manifest):
    if "__" in tag:
        src,key=tag.split("__")
        meta,means,_=transfer(src,key,d,normal,manifest)
        for field in FIELDS:
            np.testing.assert_array_equal(rows[field],meta[field])
        raw=d.cached(src,key,normal)
        subset=d.subset(src,key)
        loc={v:i for i,v in enumerate(subset["ids"])}
        x=raw[[loc[j] for j in rows["ids"]]]
        np.testing.assert_allclose(base.old.blocks(x),means,atol=2.e-7)
    else:
        if tag=="normal":
            raw=normal
            meta=base.archive.load("normal",base.archive.inventory(),evaluation=True)
            check(hash_array(raw)==base.archive.inventory()["groups"]["normal"]["pixels"],"normal pixels")
        else:
            raw,meta=load_group(d,normal,tag)
        loc={v:i for i,v in enumerate(meta["ids"])}
        ii=[loc[j] for j in rows["ids"]]
        for key in FIELDS:
            np.testing.assert_array_equal(rows[key],meta[key][ii])
        x=raw[ii]
    prior.validate(x)
    return x


def validate_scores(tag,obs,ref,model,x,pace,baseline):
    # r058 stored GPU results using a different convolution mode. First record all deviations
    # from that historical forward pass, then check the score itself on a common representation.
    np.testing.assert_array_equal(obs["views"][:,0],ref["pred"])
    comparisons = {}
    for name in ("transport","hidden","unweighted","md_signed"):
        src = "marginal" if name=="hidden" else name
        prior_value = ref["values"][:,N85.index(src)]
        next_value = obs["values"][:,SCORES.index(name)]
        rel = np.abs(next_value/prior_value-1)
        comparisons[name]=dict(max_relative=float(max(rel)),over=int(sum(rel>C["score_tol"])))
    if not any(r["over"] for r in comparisons.values()):
        crosscheck(obs,ref["values"],ref["pred"])
        return comparisons,{}
    features=[]
    for block in torch.from_numpy(x).split(C["view_batch"]):
        with prior.paced(pace):
            f=encode(model.classifier,block.to(DEVICE))
            features.append({k:f[k].cpu().numpy() for k in ("early","deep","signed","z")})
    pack={k:np.concatenate([f[k] for f in features]) for k in features[0]}
    np.testing.assert_array_equal(pack["z"].argmax(1),ref["pred"])
    full=score85(*baseline,pack)["values"]
    return comparisons,crosscheck(obs,full,ref["pred"])


def main():
    cuts=verified()
    d=base.old.reader()
    normal=d.clean("normal")
    m=Detector()
    packs,_,_=originals()
    manifest=transfer_manifest(d)
    DEST.mkdir(parents=True,exist_ok=True)
    groups={}
    link=dict(lock=digest(OUT/"lock.json"), prior=digest(prev.OUT/"evaluation.json"),
              code=digest(HERE/"evaluate86.py"))
    pace=d.Pace()
    baseline=frozen()[0]
    for tag,ref in packs.items():
        file=DEST/(tag+".npz")
        side=file.with_suffix(".json")
        if side.exists():
            meta=read(side)
            check(meta["link"]==link and meta["sha"]==digest(file),tag)
            groups[tag]=meta
            print("verified",tag,flush=True)
            continue
        x=pixels(tag,ref,d,normal,manifest)
        t=time.perf_counter()
        obs=m.run(x,pace)
        seconds=time.perf_counter()-t
        err,rechecked=validate_scores(tag,obs,ref,m,x,pace,baseline)
        np.savez_compressed(file,**obs,**{k:ref[k] for k in FIELDS})
        groups[tag]=dict(n=len(x),scenes=len(set(ref["scene"])),pixels=hash_array(x),sha=digest(file),
                         deviation=err,replayed=rechecked,seconds=seconds,peak=pace.maximum,link=link)
        write(side,groups[tag])
        fp=(obs["values"]>cuts).sum(0)
        print(tag,len(x),"hits flow/deep/shift/fixed",fp[:4],"sec",round(seconds,2),
              "temp",pace.maximum,"rest",round(pace.rest,1),flush=True)
    check(set(groups)==set(packs),"incomplete")
    write(OUT/"evaluation.json",dict(**link,groups=groups))


if __name__=="__main__":
    main()
