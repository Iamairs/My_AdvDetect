"""New scores, frozen inputs. Reuse the read-only identities and scene splits of r047."""
from pathlib import Path
import sys
import numpy as np
import torch
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT=ROOT/P["output"]
sys.path.insert(0,str(ROOT/P["reader"]))
import experiment as prior
from capture047 import scores as baseline, ORDINARY, ordinary, q8
from experiment import data, require, classifier, tensor, arrays, to_numpy, TAGS, MODEL, DEV

for path,sha in P["reader_hash"].items():
    data.checked(ROOT/P["reader"]/path,sha)
require(MODEL==P["model"] and prior.P["batch"]==P["batch"],"model or batch")
PROBE=P["probe"]
OUT.mkdir(parents=True,exist_ok=True)


def config(name):
    return yaml.safe_load((HERE/name).read_text(encoding="utf-8"))


def hashes(*files):
    return {f:data.digest(HERE/f) for f in ("base048.py","protocol.yaml",*files)}


def table(name,rows):
    import pandas as pd
    df=pd.DataFrame(rows)
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8")
    return df


def blocks(n,pace):
    for i in range(0,n,P["batch"]):
        pace()
        yield slice(i,min(i+P["batch"],n))


def inputs(tag,normal):
    if tag in ("fit","dev","cal17"):
        x=data.clean(tag)
        return x,dict(label=data.labels(tag),scene=np.array([r["parent_scene"] for r in data.records()[tag]]))
    if tag=="external":
        return data.external(),dict(data.subset(MODEL,tag),
                                   serial=np.array([r["serial"] for r in data.external_records()]))
    if tag in ORDINARY:
        return ordinary(normal,tag),data.subset(MODEL,"normal")
    if tag=="normal":
        return normal,data.subset(MODEL,tag)
    raw=tag.removeprefix("q8_")
    x=data.cached(MODEL,raw,normal)
    return (x if raw==tag else q8(x)),data.subset(MODEL,raw)


def validate_capture(tag,ctx,obs):
    require(all(np.isfinite(x).all() for x in obs.values()),tag)
    if tag in ("normal","external",*TAGS):
        require(np.array_equal(ctx["pred"],obs["pred"]),(tag,"prediction mismatch"))
    return {**{k:x for k,x in ctx.items() if k!="pred"},**obs}


def trunk(net,x):
    b=net.backbone
    return b.relu(b.bn1(b.conv1(net.normalize(x))))


def tail(net,pool):
    b=net.backbone
    f=b.layer4(b.layer3(b.layer2(b.layer1(pool))))
    h=b.avgpool(f).flatten(1)
    return h,b.fc(h),f.flatten(2).transpose(1,2)
