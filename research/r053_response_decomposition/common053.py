"""Verified, read-only access to r052. All generated artifacts stay under the new root."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=yaml.safe_load((HERE/"protocol.yaml").read_text("utf-8"))
M,R,B,I=(P[t] for t in ("metrics","runtime","budget_matched","initial"))
sys.path.insert(0,str(ROOT/P["reader"]))

import common052 as prev
from common052 import (Dataset, DEV, K, MODEL, TAGS, classifier, data, fingerprint, require, source)
from score052 import read
from fit052 import load_fit, block, BASIS
from evaluate052 import inputs, scores
from evaluate051 import cut, thresholds, mean, samples
from diagnose051 import auc
from response052 import Probe, Pace

OUT=ROOT/P["output"]
OUT.mkdir(parents=True,exist_ok=True)
archive=ROOT/P["archive"]
verify=data.read(archive/"verification.json")
require(prev.OUT==archive and verify["checked_from"]==P["base_commit"],"previous study")
require(verify["weight"]==prev.P["weight"]==P["weight"] and MODEL==P["model"],"classifier")
for path,sha in verify["sources"].items():
    data.checked(prev.HERE/path,sha)
data.checked(BASIS,P["basis"])
require(prev.E["fpr"]==M["fpr"] and M["bootstrap"]==prev.old.E["bootstrap"],"evaluation")
require(R["batch"]==prev.R["batch"] and R["thermal"]["limit"]<=prev.R["thermal"]["limit"],"pacing")


def setup():
    prev.setup()
    data.P["thermal"]=R["thermal"].copy()


def hashes(*paths):
    return {k:data.digest(HERE/k) for k in ("protocol.yaml","common053.py",*paths)}


def table(name,rows):
    file=OUT/(name+".csv")
    file.parent.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(rows)
    df.to_csv(file,index=False,encoding="utf-8")
    return df


def csv(name):
    return pd.read_csv(OUT/(name+".csv"),encoding="utf-8",float_precision="round_trip")


def identity(*files):
    return dict(source=hashes(*files),base=P["base_commit"],model=P["model"],
                weight=P["weight"],basis=P["basis"])


def directions():
    params=block(load_fit(),"kernel")
    return params["basis"][:,:int(prev.D*K["quiet_fraction"])]


def keep(tag,a):
    return a["success"] if tag in TAGS else np.ones(len(a["label"]),bool)
