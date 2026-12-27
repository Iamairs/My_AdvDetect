"""Score frozen detectors on the check and calibration scenes. No parameter selection here."""
import time

import numpy as np
import torch

from base061 import (
    DEV, basis_matrix, Probe, score, digest, check, hash_array, setup,
    identity, source, checked_model, paced, read, write, validate,
)
from model061 import S, T, E
from split061 import WORK, group, native, partition, pairs_for, negatives
from pairs061 import cells
from train061 import restore, all_models, key

TEST = WORK/"scores"
EVIDENCE = WORK/"devices.json"
CANDIDATES = [S["fit"],"transfer",*S["extra"]]
SIMPLE = ["share","gap","roughness","grid"]
METHODS = SIMPLE+[key(*args) for args in all_models()]


def freeze():
    return {key(*args):restore(args) for args in all_models()}


def sources():
    return identity("model061.py","split061.py","network.yaml","train061.py","evaluate061.py")


def archive_scores():
    return {key(*a):digest(WORK/"weights"/(key(*a)+".pt")) for a in all_models()}


def columns(x):
    # Two cheap single-image controls, squared first differences and distance to the 8-bit lattice.
    h = np.diff(x,axis=-1)
    v = np.diff(x,axis=-2)
    g = x*255
    return dict(roughness=(h*h+v.transpose(0,1,3,2)).mean((1,2,3),dtype=float),
                grid=np.abs(g-np.rint(g)).mean((1,2,3),dtype=float))


@torch.no_grad()
def fast(models,arr,pace,net=None):
    validate(arr)
    result = {k:[] for k in models}
    if net is not None:
        result["pred"] = []
    for bx in torch.from_numpy(arr).split(E["batch"]):
        with paced(pace):
            batch = bx.to(DEV)
            for k,fn in models.items():
                result[k].append(fn(batch))
            if net is not None:
                result["pred"].append(net(batch).argmax(1))
    return {k:torch.cat(a).cpu().numpy() for k,a in result.items()}


def panel(d, raw, split):
    yield "cal",*group(d,raw,"normal",split["cal"])
    scenes = split["check"]
    x,y,a,b = native(d,raw,scenes)
    yield "normal",x,a
    yield S["fit"],y,b
    for tag in ["transfer",*S["extra"],*S["controls"]]:
        yield tag,*group(d,raw,tag,scenes)
    ctl = negatives(x,y,S["noise_seed"]+1)
    for name in S["matched"]:
        yield name,ctl[name],a


def select(tag,info,clean,actual):
    if tag not in CANDIDATES:
        return np.ones(len(info["ids"]),dtype=bool)
    pos = {k:j for j,k in enumerate(clean["ids"])}
    j = np.asarray([pos[k] for k in info["ids"]])
    for name in ("label","scene"):
        np.testing.assert_array_equal(info[name],clean[name][j])
    correct = clean["label"][j]==clean["pred"][j]
    return info["success"] & correct & (info["label"]!=actual)


def save_pairs(d,models,pace,normal,info,other):
    p = pairs_for(normal,other[S["fit"]],info)
    for tag,y in other.items():
        for strict in [True,False]:
            z, _ = cells(normal,y,p,strict)
            out = fast(models,z.reshape(-1,*normal.shape[1:]),pace)
            a = {k:v.reshape(-1,4) for k,v in out.items()}
            name = "interior" if strict else "full"
            d.store_pack(WORK/"correspondence"/(tag+"_"+name+".npz"),
                         dict(a,ids=info["ids"][p],scene=info["scene"][p],pairs=p),
                         dict(inputs=hash_array(z),source=sources(),tag=tag,view=name))


def main():
    setup()
    start = time.monotonic()
    d = source()
    split = partition(d)
    fit = read(WORK/"fit_inputs.json")
    check({k:v.tolist() for k,v in split.items()}==fit["scenes"],"changed split")
    check(not set(fit["parents"])&set(split["check"]),"leak")
    d.P["thermal"] = T["thermal"].copy()
    pace = d.Pace()
    net = checked_model()
    probe,basis = Probe(net),basis_matrix()
    models = freeze()
    weights = archive_scores()
    meta = dict(fit=digest(WORK/"fit_inputs.json"),sources=sources(),weights=weights)
    raw = d.clean("normal")
    alternative = {}
    clean = {}
    details = {}
    for tag,x,a in panel(d,raw,split):
        if tag=="normal":
            normal,clean=x,a
        if tag in (S["fit"],"transfer",*S["matched"]):
            np.testing.assert_array_equal(a["ids"],clean["ids"])
            alternative[tag] = x
        single = score(probe,basis,x,pace)
        pred = single.pop("pred")
        if tag not in ("transfer",*S["matched"]):
            # Very close ties can move between batches. Record discrepancies before filtering.
            mismatch = int((a["pred"]!=pred).sum())
        else:
            mismatch = None
        out = dict(**columns(x),**single,**fast(models,x,pace))
        check(set(out)==set(METHODS) and all(np.isfinite(v).all() for v in out.values()), tag)
        keep = select(tag,a,clean,pred)
        values = dict(out,ids=a["ids"],scene=a["scene"],label=a["label"],pred=pred,used=keep,
                      previous=a["success"],previous_pred=a["pred"])
        if tag in CANDIDATES:
            rounded = np.rint(x*255)/255
            q = fast(models,rounded,pace,net)
            qpred = q.pop("pred")
            values.update({"q8_"+k:v for k,v in q.items()})
            values.update(qpred=qpred,qkeep=keep & (qpred!=a["label"]))
        d.store_pack(TEST/(tag+".npz"),values,dict(meta,tag=tag,pixels=hash_array(x)))
        details[tag]=dict(rows=len(x),used=int(keep.sum()), changed=mismatch,
                          pixels=hash_array(x),file=digest(TEST/(tag+".npz")))
        print(tag,"n",len(x),"used",int(keep.sum()),"changed",mismatch,
              "sec",round(time.monotonic()-start,1),"peak",pace.maximum,flush=True)
    save_pairs(d,models,pace,normal,clean,alternative)
    write(EVIDENCE,dict(meta,details=details,temperature=pace.maximum,elapsed=time.monotonic()-start,
                        torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),
                        pairs={p.stem:digest(p) for p in (WORK/"correspondence").glob("*.npz")}))


if __name__=="__main__":
    main()
