"""Use only r056's detector-fitting scenes. No r056 evaluation images enter the model."""
import numpy as np

from base061 import (
    P, D, OUT, INFO, validate, source, load_group, old_target, check, digest,
    hash_array, identity, read, write,
)
from pairs061 import rms, noise, match, cells
from model061 import CFG, S, E

WORK = OUT/"network"


def partition(d):
    verify = read(OUT/"pilot.json")
    check(digest(OUT/CFG["pilot"])==verify["scores"] and verify["primary_clear"]
          and verify["transfer_clear"],"pilot first")
    check(P["weight"]==verify["weight"] and INFO["digest"]==verify["digest"],"archive")
    a = d.subset(P["model"],"normal")
    screen = a["fold"]==S["fold"]
    check(S["fold"]==D["screen"]==0 and S["fit"]==D["primary"],"scope")
    sc = np.unique(a["scene"][screen])
    check(len(sc)==sum(S["scenes"]), "screen size")
    blocks = np.split(np.random.default_rng(S["seed"]).permutation(sc), np.cumsum(S["scenes"])[:-1])
    loc = [np.flatnonzero(np.isin(a["scene"],b)) for b in blocks]
    np.testing.assert_array_equal(np.sort(np.concatenate(loc)), np.flatnonzero(screen))
    check(list(map(len,loc))==S["counts"], "partial split")
    sets = dict(zip(("fit","cal","check"),blocks,strict=True))
    for name,others in sets.items():
        for other in set(sets)-{name}:
            check(not set(others)&set(sets[other]),"scene leak")
    return sets


def group(d, normal, name, scenes):
    if name=="transfer":
        x, a, b = old_target(d,normal,S["other"])
        check(b==read(OUT/"pilot.json")["inputs"]["transfer"], "origin")
    else:
        x,a = load_group(d, normal, name)
    ix = np.flatnonzero(np.isin(a["scene"],scenes))
    sub = {k:a[k][ix].copy() for k in ("ids","scene","fold","label","pred","success")}
    check((sub["fold"]==S["fold"]).all(),"fitting fold only")
    images = np.ascontiguousarray(x[ix])
    validate(images)
    return images, sub


def native(data, normal, scenes):
    x, info = group(data,normal,"normal",scenes)
    y, other = group(data,normal,S["fit"],scenes)
    for k in ("scene","ids","label"):
        np.testing.assert_array_equal(info[k],other[k])
    return x, y, info, other


def pairs_for(x,y,a):
    p = match(a["label"],x.mean((1,2,3),dtype=float),rms(y-x),D)
    check(len(np.unique(p))==p.size,"pair reuse")
    # One chip for a given class per parent scene is not assumed.
    check(np.all(a["label"][p[:,0]]==a["label"][p[:,1]]),"pair labels")
    return p


def negatives(x,y,seed):
    rng = np.random.default_rng(seed)
    scale = rms(y-x)
    control = {key:noise(x,scale,key,rng,D) for key in S["matched"]}
    amp = S["uniform"]
    control["uniform"] = np.clip(x+rng.uniform(-amp,amp,x.shape).astype("f"),0,1)
    return control


def fit_data():
    d = source()
    split = partition(d)
    x,y,a,b = native(d,d.clean("normal"),split["fit"])
    p = pairs_for(x,y,a)
    strict, _ = cells(x,y,p,True)
    peers = negatives(x,y,S["noise_seed"])
    fields = dict(clean=x[p],positive=y[p],strict=strict,
                  nuisance=np.stack([v[p] for v in peers.values()],axis=1))
    manifest = dict(sources=identity("model061.py","split061.py","network.yaml"),
                    ids=a["ids"].tolist(),parents=a["scene"].tolist(),pairs=p.tolist(),
                    used=int(p.size), scenes={k:v.tolist() for k,v in split.items()},
                    inputs={k:hash_array(z) for k,z in fields.items()},
                    dataset=INFO["digest"],source_hash=INFO["inputs"][S["fit"]]["sha256"],
                    weight=P["weight"], archived_success=int(b["success"][p].sum()))
    if (WORK/"fit_inputs.json").is_file():
        check(manifest==read(WORK/"fit_inputs.json"),"stale fit images")
    else:
        write(WORK/"fit_inputs.json",manifest)
    return d,fields
