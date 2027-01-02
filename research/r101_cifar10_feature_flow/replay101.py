"""Replay frozen ResNet18 results on exactly the r100 CIFAR-10 direct and transfer cases."""
import yaml
from base101 import (DS, NAME, OUT, P, R, HERE, DEV, REF, OLD, np, torch, origin, save, read, write,
                     hash_array, arrays, digest, cuts, check, normal_source, Encoder)
from score101 import LOCK, PARAM, CAL, Measurement, locked
import evaluate100 as r100
from report88 import measure, read_groups
from fit100 import load_normal
from evaluate88 import Archive

Q = yaml.safe_load((HERE/"replay.yaml").read_text(encoding="utf-8"))
DIR = OUT/"verified_scores"
PAIR = [(NAME,"normal")]+[(s,k) for s in P["sources"] for k in P["conditions"]]
KEY = {(s,k):r100.group_key(NAME,s,k) for s,k in PAIR}


def signature():
    check(digest(LOCK)==Q["lock"] and r100.stamp()["frozen"]==REF["frozen100"],"lock")
    return dict(lock=Q["lock"],prior=r100.stamp(),code=digest(HERE/"replay101.py"),
                replay=digest(HERE/"replay.yaml"),controls=Q["prior_controls"],
                registered={k:digest(r100.OUT/DS/NAME/(k+".json")) for k in ("direct","transfer")})


def old_row(s,k):
    data,rec = r100.recover(DS,NAME,s,k)
    stage = "direct" if s==NAME else "transfer"
    log = read(r100.OUT/DS/NAME/(stage+".json"))
    check(log["groups"][KEY[s,k]]==rec,"r100 replay")
    return data,rec


def inputs(archive,s,k):
    bank,log = old_row(s,k)
    # Reproduce the original batch layout of r088 for direct observations.
    # One FGSM row was excluded by the archived prediction check after encoding.
    if s==NAME:
        old,info = r100.recorded(DS,s,k)
        raw,keys,origin_info = archive.load(s,k)
        check(hash_array(raw)==info["pixels"] and origin_info["target"]==info["origin"]["target"],k)
        for col in r100.FIELDS:
            np.testing.assert_array_equal(keys[col],old[col])
        keep = old["valid"]
    else:
        x,keys,_,_ = r100.inputs(archive,s,k)
        include = np.isin(keys["ids"],bank["ids"])
        raw = x[include]
        keys = {name:value[include] for name,value in keys.items()}
        keep = np.ones(len(raw),dtype=bool)
    for col in r100.FIELDS:
        np.testing.assert_array_equal(keys[col][keep],bank[col])
    check(log["pixels"]==hash_array(raw[keep]),"r100 pixels")
    return raw,keep,bank,log


def restore(s,k):
    path = DIR/(KEY[s,k]+".npz")
    record = read(path.with_suffix(".json"))
    check(record["sha"]==digest(path) and record["signature"]==signature(),"score file")
    bank,prior = old_row(s,k)
    item = arrays(path)
    check(prior["sha"]==record["prior"] and prior["pixels"]==record["pixels"],"reference changed")
    for field in r100.FIELDS:
        np.testing.assert_array_equal(bank[field],item[field])
    np.testing.assert_array_equal(item["views"][:,0],bank["pred"])
    return item,record


def readout():
    lock = locked()
    prev = load_normal(DS,NAME)
    ix = [prev["methods"].index(k) for k in Q["prior_controls"]]
    methods = lock["methods"]+Q["prior_controls"]
    fixed = np.concatenate([lock["cuts"],np.array(prev["cuts"])[ix]])
    orig_cal = arrays(r100.OUT/DS/NAME/"source.npz")
    new_cal = arrays(CAL)
    for k in ("ids","label","scene"):
        np.testing.assert_array_equal(orig_cal[k],new_cal[k])
    np.testing.assert_array_equal(orig_cal["pred"],new_cal["views"][:,0])
    np.testing.assert_array_equal(cuts(np.column_stack([new_cal["values"],orig_cal["values"][:,ix]]),True),fixed)
    check(len(set(methods))==len(methods),"method names")
    return methods,fixed,ix


def evaluate():
    signature()
    methods,fixed,ix = readout()
    src,sampler,ref = normal_source()
    enc = Encoder(src,sampler)
    detector = Measurement(enc,arrays(PARAM))
    prior,prior_methods,_,_ = read_groups(DS,NAME)
    archive = Archive(src)
    DIR.mkdir(exist_ok=True)
    logs = {}
    for s,k in PAIR:
        key = KEY[s,k]
        path = DIR/(key+".npz")
        if not path.with_suffix(".json").exists():
            stamp = signature()
            x,keep,prev,meta = inputs(archive,s,k)
            obs = enc.extract(x,True)
            keys,all_rows = detector.run(obs)
            rec = {col:v[keep] for col,v in all_rows.items()}
            check(keys+Q["prior_controls"]==methods,"score names")
            np.testing.assert_array_equal(rec["views"][:,0],prev["pred"])
            if k!="normal":
                ii = np.searchsorted(normal["ids"],prev["ids"])
                for field in ("ids","label","scene"):
                    np.testing.assert_array_equal(normal[field][ii],prev[field])
                check((normal["views"][ii,0]==prev["label"]).all() and
                      (prev["pred"]!=prev["label"]).all() and
                      (prev["archived"]!=prev["label"]).all(),"positive sample")
            if s==NAME:
                before = prior[k]
                np.testing.assert_array_equal(rec["views"],before["views"])
                np.testing.assert_array_equal(prev["ids"],before["ids"])
                np.testing.assert_allclose(rec["values"][:,keys.index("within_md")],
                    before["values"][:,prior_methods.index("within_md")],rtol=1.e-5,atol=1.e-7)
            rec.update({f:prev[f] for f in r100.FIELDS})
            rec["values"] = np.column_stack([rec["values"],prev["values"][:,ix]])
            check(np.isfinite(rec["values"]).all(),"finite results")
            check(stamp==signature(),"changed replay")
            np.savez_compressed(path,**rec)
            write(path.with_suffix(".json"),dict(signature=stamp,prior=meta["sha"],pixels=meta["pixels"],
                  sha=digest(path),source=s,condition=k,n=int(keep.sum()),encoded=len(x),peak=src.pace.maximum))
        item,info = restore(s,k)
        logs[key] = info
        if k=="normal":
            normal = item
            line = cuts(normal["values"])
        active = ("flow","scaled_mse","transport","local_raw","matrix","flow_16","md_deep","within_md")
        idx = [methods.index(m) for m in active]
        alarm = (item["values"]>(fixed if k=="normal" else line)).mean(0)
        print(key,len(item["ids"]),"fixed FPR" if k=="normal" else "TPR@5",np.round(100*alarm[idx],2),flush=True)
    result = dict(signature=signature(),groups=logs,methods=methods,fixed=fixed.tolist(),roc=line.tolist())
    f = OUT/"evaluation.json"
    if f.exists():
        check(result==read(f),"evaluation")
    else:
        write(f,result)
    print("evaluation",digest(f),flush=True)


if __name__=="__main__":
    evaluate()
