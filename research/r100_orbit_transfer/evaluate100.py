"""Replay the authenticated existing examples, with no detector refit or sample generation."""
import time
import argparse
import traceback
import yaml
from base100 import (P, H, OUT, HERE, TARGETS, np, torch, setup, Source, check, digest, source,
                     cuts, read, write, hash_array, model_hash, scope)
from orbit100 import Detector,Views
from fit100 import load_normal,frozen
from evaluate88 import Archive,binding,tags,load as original

Q = yaml.safe_load((HERE/"replay.yaml").read_text(encoding="utf-8"))
FIELDS = ("ids","label","scene","archived")
ORDER = [tuple(row) for row in Q["order"]]
check(sorted(ORDER)==sorted((d,n) for d in TARGETS for n in TARGETS[d]),"receivers")


def stamp():
    check(frozen()==Q["frozen"],"all detectors must be frozen")
    return dict(frozen=Q["frozen"],code=digest(HERE/"evaluate100.py"),config=digest(HERE/"replay.yaml"))


def group_key(name,src,tag):
    return tag if name==src else src+"__"+tag


def panels(ds,name,kind):
    if kind=="direct":
        return [(name,tag) for tag in tags(ds)]
    return [(s,t) for s in TARGETS[ds] if s!=name for t in P["transfer"][ds]]


def data_file(ds,name,src,tag):
    return OUT/ds/name/"scores"/(group_key(name,src,tag)+".npz")


def link(ds,name,src,tag):
    return dict(**stamp(),dataset=ds,receiver=name,source=src,condition=tag,
                old=digest(source.OUT/ds/src/"evaluation.json"),
                target_weight=model_hash(ds,name),source_weight=model_hash(ds,src))


def recover(ds,name,src,tag):
    file = data_file(ds,name,src,tag)
    meta = read(file.with_suffix(".json"))
    check(meta["link"]==link(ds,name,src,tag) and digest(file)==meta["sha"],str(file))
    with np.load(file,allow_pickle=False) as f:
        obs = dict(f)
    check(len(obs["ids"])==meta["n"] and np.isfinite(obs["values"]).all(),"scores")
    return obs,meta


def recorded(ds,src,tag):
    path = source.OUT/ds/src
    raw,info = original(path,tag,binding(ds,src))
    check(info==read(path/"evaluation.json")["groups"][tag],"historical group")
    return raw,info


def inputs(archive,src,tag):
    old,info = recorded(archive.ds,src,tag)
    x,meta,origin = archive.load(src,tag)
    check(hash_array(x)==info["pixels"] and origin["target"]==info["origin"]["target"],tag)
    for k in FIELDS:
        np.testing.assert_array_equal(meta[k],old[k])
    keep = old["valid"]
    return x[keep],{k:v[keep] for k,v in meta.items()},old["views"][keep,0],info


def score_one(archive,detector,lock,normal,src,tag):
    ds,name = archive.ds,detector.name
    file = data_file(ds,name,src,tag)
    if file.with_suffix(".json").exists():
        return recover(ds,name,src,tag)
    file.parent.mkdir(exist_ok=True,parents=True)
    started = time.perf_counter()
    provenance = link(ds,name,src,tag)
    x,meta,pred,prior = inputs(archive,src,tag)
    count = len(x)
    clean = tag in ("normal","external")
    if clean:
        eligible = valid = np.ones(count,bool)
    else:
        if src!=name:
            # Only consider historical source successes confirmed by the current replay.
            found,_ = recover(ds,src,src,tag)
            keep = np.isin(meta["ids"],found["ids"])
            np.testing.assert_array_equal(meta["ids"][keep],found["ids"])
            x,pred = x[keep],pred[keep]
            meta = {k:v[keep] for k,v in meta.items()}
            count = len(x)
        ix = np.searchsorted(normal["ids"],meta["ids"])
        for key in ("ids","label","scene"):
            np.testing.assert_array_equal(normal[key][ix],meta[key])
        eligible = (normal["pred"][ix]==meta["label"]) & (normal["archived"][ix]==meta["label"])
        if src==name:
            valid = eligible.copy()
        else:
            pred = detector.predict(x)
            valid = eligible & (pred!=meta["label"])
    x,pred = x[valid],pred[valid]
    meta = {k:v[valid] for k,v in meta.items()}
    if len(x):
        names,obs = detector.run(x)
        check(names==lock["methods"],"locked measurement")
    else:
        check(src!=name and normal is not None,"empty direct")
        obs = {k:v[:0] for k,v in normal.items() if k not in FIELDS}
    diff = int((obs["pred"]!=pred).sum())
    ok = np.ones(len(x),bool) if clean else obs["pred"]!=meta["label"]
    if tag=="normal":
        np.testing.assert_array_equal(meta["ids"],detector.src.ids["normal"])
    final = {k:v[ok] for k,v in {**meta,**obs}.items()}
    n = int(ok.sum())
    check((src!=name or n>0) and len(np.unique(final["ids"]))==n,"valid IDs")
    np.savez_compressed(file,**final)
    rec = dict(link=provenance,sha=digest(file),source_sha=prior["sha"],
               pixels=hash_array(x[ok]) if n else None,source_valid=count,eligible=int(eligible.sum()),n=n,
               replay_prediction_difference=diff,excluded_after_screen=int((~ok).sum()),
               seconds=time.perf_counter()-started,temperature_peak=detector.src.pace.maximum)
    check(link(ds,name,src,tag)==provenance,"evaluation changed")
    write(file.with_suffix(".json"),rec)
    return final,rec


def run_one(ds,name,kind,archive,views):
    lock = load_normal(ds,name)
    src = archive.src
    check(lock["identity"]==src.identity and lock["field"]==views.sha and lock["speed"]==views.speed_sha,
          "evaluation identities")
    detector = Detector(src,name,views)
    normal = None if kind=="direct" else recover(ds,name,name,"normal")[0]
    folder = OUT/ds/name
    rec = {}
    idx = [lock["methods"].index(k) for k in ("scaled_3","scaled_21","flow_3","flow_21")]
    for origin,tag in panels(ds,name,kind):
        group,info = score_one(archive,detector,lock,normal,origin,tag)
        key = group_key(name,origin,tag)
        rec[key] = info
        if tag=="normal":
            normal = group
        n = len(group["ids"])
        ct = np.array(lock["cuts"]) if tag in ("normal","external") else cuts(normal["values"])
        pct = np.round(100*(group["values"][:,idx]>ct[None,idx]).mean(0),2) if n else []
        print(ds,name,key,n,"fixed-FPR" if tag in ("normal","external") else "TPR5",pct,
              "s",round(info["seconds"],1),"peak",info["temperature_peak"],flush=True)
    dst = folder/(kind+".json")
    obj = dict(stamp=stamp(),groups=rec)
    if dst.exists():
        check(read(dst)==obj,dst.name)
    else:
        write(dst,obj)


def run(kind,order):
    failed = []
    cache = {}
    for ds,name in order:
        try:
            if ds not in cache:
                cache[ds] = Archive(Source(ds)),Views(ds)
            run_one(ds,name,kind,*cache[ds])
        except Exception:
            traceback.print_exc()
            failed.append((ds,name))
        torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"failed groups: {failed}")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["direct","transfer","all"])
    p.add_argument("--target",choices=[d+"/"+n for d,n in ORDER])
    args = p.parse_args()
    setup()
    print(stamp(),flush=True)
    if args.target:
        check(args.stage!="all","single target: use direct or transfer")
    for action in (("direct","transfer") if args.stage=="all" else (args.stage,)):
        run(action,ORDER if not args.target else [tuple(args.target.split("/"))])
