"""Identity checks and normal-only data access for the r100 transfer screen."""
from pathlib import Path
import csv
import os
import sys
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT/P["output"]
sys.path[:0] = [str(HERE.parent/n) for n in ("r088_cross_classifier","r099_orbit_rank")]
import common88 as source
from common88 import (torch, np, Source, check, read, write, hash_array, digest, cuts,
                      paced, model_hash, check_x, scope)
import orbit99 as orbit
from orbit99 import model as field
from evaluate88 import frozen as input_stamp
from fit88 import validate as normal_stamp

B, R, H, T = (P[k] for k in ("bindings","runtime","paths","rgb_fit"))
DEV = R["device"]
TARGETS = P["targets"]
G = H["cycle"]
check(source.S["ridge"] == P["score"]["ridge"] and source.S["alpha"] == P["score"]["alpha"],"metric")
check(H["seed"] == orbit.P["seed"] and G == orbit.G and DEV == source.DEVICE == field.DEV,"path")
check(digest(source.HERE/"protocol.yaml") == B["prior_protocol"],"r088")
check(input_stamp()==B["statistics"],"normal statistics")
check(digest(field.OUT/"training.json")==B["coordinates"],"normal field")
check(digest(orbit.OUT/"lock.json")==B["mstar_flow"],"flow identity")
check(digest(orbit.OUT/"无网络消融"/"lock.json")==B["mstar_scaled"],"scaled identity")
check(all(list(scope(ds)["targets"])==names for ds,names in TARGETS.items()),"targets")
for ds in TARGETS:
    check(set(P["joint"][ds])<=set(P["transfer"][ds])<=set(scope(ds)["conditions"]),"panels")


def setup():
    source.setup()
    torch.manual_seed(T["seed"])
    check(source.R["thermal"]==R["temperature_limit"],"pace")


def signature(*scripts):
    refs = [HERE/p for p in ("protocol.yaml","base100.py","rgb100.py",*scripts)]
    refs += [source.HERE/p for p in ("protocol.yaml","common88.py","fit88.py","evaluate88.py")]
    refs += [field.HERE/"field98.py",field.HERE/"protocol.yaml",orbit.HERE/"orbit99.py",orbit.HERE/"protocol.yaml"]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in refs}


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def checked_source(src, name):
    ds = src.ds
    path = source.OUT/ds/name
    binding = read(source.OUT/"frozen.json")
    check(digest(path/"lock.json")==binding["locks"][ds][name],name)
    spec = read(path/"lock.json")
    stamp = normal_stamp(src,name,spec["link"]["sampler"])
    check(stamp["link"]["target"]==model_hash(ds,name),"classifier checkpoint")
    return path,stamp


def frozen_field(ds):
    if ds=="mstar":
        _,p = orbit.previous()
        file = field.OUT/"field.pt"
    else:
        folder = OUT/ds
        meta = read(folder/"training.json")
        check(meta["code"]==signature(),"RGB training code")
        for name,sha in meta["files"].items():
            check(digest(folder/name)==sha,name)
        with np.load(folder/"stats.npz",allow_pickle=False) as f:
            p = dict(f)
        file = folder/"field.pt"
    net = field.Field(p).to(DEV)
    state = torch.load(file,weights_only=True,map_location=DEV)
    for k in ("basis","mu","sd"):
        torch.testing.assert_close(getattr(net,k),state[k],rtol=0.,atol=0.)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False),digest(file)
