"""在已锁定的同一批成功误判上比较，所有神经网络前向仅使用 GPU。"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from features import (P,OUT,HERE,TARGET,ev,read,write,digest,b,pack,unpack,stamp,
                      collect,identity,load,data,Pace,check)
from fit import verify,score,names,reload_heads,LOCK,limits
from metrics074 import metrics,families,NORMALS


def groups():
    return ["normal",*ev.groups(TARGET)]


def manifest(tag):
    return dict(**identity(tag),freeze=digest(LOCK))


def scores():
    verify()
    return {tag:unpack(OUT/"scores"/(tag+".npz"),
            identity(tag) if tag=="normal" else manifest(tag)) for tag in groups()}


def replay():
    verify()
    b.setup()
    collect(ev.groups(TARGET))
    models,r = reload_heads()
    pace = Pace(data())
    pace.queue = OUT/"temperature.json"
    for tag in groups():
        g = load(tag)
        if tag not in NORMALS:
            check((g["label"]!=g["pred"]).all(),tag)
        row,_ = score(g,models,r,pace)
        path = OUT/"scores"/(tag+".npz")
        if tag=="normal":
            stored = unpack(path,identity(tag))
            for key in names():
                np.testing.assert_array_equal(stored[key],row[key])
        else:
            pack(path,row,manifest(tag))
    print(stamp(),"scored",len(groups()),flush=True)


def method(key):
    return key.rsplit("_",1)[0] if key.rsplit("_",1)[0] in P["methods"] else key


def summarize():
    g = scores()
    cuts = verify()["limits"]
    check(limits(g["normal"])==cuts,"changed thresholds")
    q = dict(limits={k:dict(fixed={m:cuts[m][ref] for m in names()})
                     for k,ref in [("1","2"),("2","1"),("pilot","same")]})
    tables = metrics(TARGET,"confirm",g,q,names(),["fixed","same_fp"])
    for data_rows,file,keys in zip(tables,["summary","detail","controls"],[[],["tag"],["group","subset"]]):
        df = pd.DataFrame(data_rows)
        df.to_csv(OUT/(file+"_runs.csv"),index=False,encoding="utf-8")
        df["method"] = df["method"].map(method)
        df = df.groupby(["rule","method",*keys],as_index=False).mean(numeric_only=True)
        df.to_csv(OUT/(file+".csv"),index=False,encoding="utf-8")
        if file=="summary":
            view = ["normal",*[k for family in families(TARGET) for k in [family+"_auc",family]],
                    "external","noise_8","gaussian4","speckle","brightness"]
            print((df.set_index(["rule","method"])[view]*100).round(2).to_string())
    write(OUT/"finished.json",dict(at=stamp(),freeze=digest(LOCK),code=digest(HERE/"evaluate.py"),
          archive=digest(ev.DONE),counts={tag:len(v["ids"]) for tag,v in g.items()}))


if __name__=="__main__":
    with threadpool_limits(1):
        replay()
        summarize()
