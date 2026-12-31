"""Evaluate the precomputed quadratic form, the original scoring head and plain covariance controls."""
from pack86 import (CFG, FOLDER, METHODS, HERE, OUT, DST, NAMES, np, prior, base, digest, read, write,
                    load, compute, compare, check)
from local86 import S, indices
from evaluate86 import pixels, transfer_manifest, FIELDS, hash_array
from explain86 import collect as reference
from report85 import report
import csv


def save(name,rows):
    with (FOLDER/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signature():
    return dict(lock=digest(FOLDER/"lock.json"),reference=digest(DST/"evaluation.json"),
                code=digest(HERE/"replay86.py"))


def replay():
    package,cuts=load()
    data,ref_cuts,ref_limits,_=reference()
    d=base.old.reader()
    normal=d.clean("normal")
    pace=d.Pace()
    manifest=transfer_manifest(d)
    files=read(DST/"evaluation.json")["groups"]
    meta={}
    diag=[]
    for tag,ref in data.items():
        path=FOLDER/(tag+".npz")
        side=path.with_suffix(".json")
        if side.exists():
            rec=read(side)
            check(rec["binding"]==signature() and rec["sha"]==digest(path),tag)
            with np.load(path,allow_pickle=False) as f:
                result=dict(f)
        else:
            x=pixels(tag,ref,d,normal,manifest)
            check(hash_array(x)==files[tag]["pixels"],tag)
            result=compute(package,x,pace)
            compare(result,ref)
            np.savez_compressed(path,**result,**{k:ref[k] for k in FIELDS})
            rec=dict(binding=signature(),sha=digest(path),n=len(x),pixels=files[tag]["pixels"])
            write(side,rec)
        err=compare(result,ref)
        meta[tag]=rec
        if tag=="normal":
            test=indices(result["values"],S["alpha"])
        for key,target in [("matrix","raw_gaussian"),("neural","local_raw"),("center","raw_center")]:
            i,j=METHODS.index(key),NAMES.index(target)
            a,b=result["values"][:,i],ref["values"][:,j]
            diag.append(dict(group=tag,n=len(a),method=key,max_relative=err[key],
                        max_absolute=float(abs(a-b).max()),different_fixed=int(sum((a>cuts[i])!=(b>ref_cuts[j]))),
                        different_roc=int(sum((a>test[i])!=(b>ref_limits[j])))))
        print(tag,len(a),"peak",pace.maximum,"delta",round(err["matrix"],8),flush=True)
    save("equivalence.csv",diag)
    write(FOLDER/"evaluation.json",dict(binding=signature(),groups=meta,check=digest(FOLDER/"equivalence.csv")))


def collect():
    info=read(FOLDER/"evaluation.json")
    check(info["binding"]==signature() and info["check"]==digest(FOLDER/"equivalence.csv"),"package")
    cuts=np.array(read(FOLDER/"lock.json")["cuts"])
    data={}
    for tag,rec in info["groups"].items():
        f=FOLDER/(tag+".npz")
        check(digest(f)==rec["sha"],tag)
        with np.load(f,allow_pickle=False) as p:
            data[tag]=dict(p)
    return data,cuts,indices(data["normal"]["values"],S["alpha"])


def main():
    replay()
    files=report(*collect(),METHODS,save,CFG)
    write(FOLDER/"report.json",dict(source=digest(FOLDER/"evaluation.json"),
          files={k:digest(FOLDER/k) for k in files}))


if __name__=="__main__":
    main()
