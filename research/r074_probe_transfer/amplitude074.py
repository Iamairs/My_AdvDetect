"""补充的正常图机制检查。对每幅图把改动范数调到一致，读取两台冻结分类器。"""
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from base074 import (HERE, OUT, SEEDS, TARGETS, BATCH, b, data, check, stamp, op,
                     signatures, digest, hash_array, write, pack, unpack)
from gpu074 import Pace, binding
from base074 import DEV, load_probe, Readout, classifier, paced
from train074 import trained
from metrics074 import alias, save
import calibrate074 as cal

C = yaml.safe_load((HERE/"amplitude.yaml").read_text(encoding="utf-8"))
DEST = OUT / "amplitude"


def lengths(x):
    return x.square().flatten(1).mean(1).sqrt()


def shorten(x, delta, ref, fraction):
    weight = fraction*ref/lengths(delta)
    other = x + delta*weight[:,None,None,None]
    torch.testing.assert_close(lengths(other-x),fraction*ref,atol=2e-7,rtol=2e-6)
    check((weight<=1+1e-6).all() and (other>=-1e-6).all() and (other<=1+1e-6).all(),"legal range")
    return other


def endpoints(x,nets):
    changes = {k:op.mirror(x,p)-x for k,p in nets.items()}
    q = {"endpoint_"+k:x+d for k,d in changes.items()}
    for group, keys in zip(C["labels"],C["sets"],strict=True):
        norms = torch.stack([lengths(changes[k]) for k in keys])
        minimum = norms.amin(0)
        check(minimum.min()>0, "trivial operation")
        for part in C["lengths"]:
            for k in keys:
                name = group+"_"+str(part)+"_"+k
                q[name] = shorten(x,changes[k],minimum,part)
    return q


def stat(multiplicity, values):
    rank = np.argsort(values)
    c = np.cumsum(multiplicity[:,rank],axis=1)
    def select(i):
        return values[rank[np.argmax(c>=i[:,None],axis=1)]]
    med = (select((c[:,-1]+1)//2)+select(c[:,-1]//2+1))/2
    return np.quantile(med,[.025,.975])


def summarize(seed, obs):
    rows=[]
    _,idx = np.unique(obs["scene"],return_inverse=True)
    nscene = idx.max()+1
    g=np.random.default_rng(C["bootstrap_seed"])
    w=g.multinomial(nscene,np.full(nscene,1/nscene),size=C["draws"])[:,idx]
    for group,keys in [("endpoint",C["probes"]),*zip(C["labels"],C["sets"],strict=True)]:
        for frac in ([None] if group=="endpoint" else C["lengths"]):
            prefix=group+"_" if frac is None else group+"_"+str(frac)+"_"
            for target in TARGETS:
                own,other=alias(target)
                baseline=obs[target+"_"+prefix+own]
                for k in keys:
                    value=obs[target+"_"+prefix+k]
                    ratio=value/baseline
                    lower,upper=stat(w,ratio)
                    rows.append(dict(target=target,seed=seed,group=group,
                        fraction=frac if frac is not None else 1.,probe=k,n=len(value),
                        n_scene=nscene,move=np.median(obs["motion_"+prefix+k]),
                        response=np.median(value), median_ratio=np.median(ratio),
                        lower=lower, upper=upper, larger=int((value>baseline).sum())))
    return rows


@torch.inference_mode()
def run():
    lock=trained()
    check(C["training_sha"]==lock and C["seeds"]==SEEDS, "training mismatch")
    b.setup()
    d=data()
    x=torch.from_numpy(d.clean(C["group"])[b.split(d)[C["group"]]])
    b.validate(x.numpy())
    check(len(x)==C["images"]==128 and C["group"]=="dev", "normal dev only")
    scene=b.scenes(d,"dev",b.split(d)["dev"])
    conf=dict(code=signatures("amplitude.yaml","amplitude074.py"),training=lock,
              runtime=binding(),device=DEV,pixels=hash_array(x.numpy()))
    pace=Pace(d)
    pace()
    x=x.to(DEV)
    result=[]
    for i,seed in enumerate(C["seeds"]):
        file=DEST/(str(seed)+".npz")
        if file.with_suffix(".json").exists():
            rows=unpack(file,dict(**conf,seed=seed))
        else:
            rows={"scene":scene}
            nets={k:load_probe(seed,p) for k,p in (("R","resnet18"),("V","vgg19"),("P","pixel"))}
            parts=[]
            for a in x.split(BATCH):
                with paced(pace):
                    parts.append(endpoints(a,nets))
            views={k:torch.cat([a[k] for a in parts]) for k in parts[0]}
            del parts,nets
            for name,v in views.items():
                rows["motion_"+name]=lengths(v-x).cpu().numpy()
            for target in TARGETS:
                pace()
                net=Readout(target,classifier(target))
                def readout(v):
                    parts=[]
                    for a in v.split(BATCH):
                        with paced(pace):
                            parts.append(net(a,False))
                    return torch.cat(parts)
                before=readout(x)
                ref=unpack(cal.path(target,"dev"),dict(target=target,tag="dev"))
                for name,v in views.items():
                    a=(readout(v)-before).square().mean(1).cpu().numpy()
                    rows[target+"_"+name]=a
                    if name.startswith("endpoint_"):
                        key=name[-1]+("" if i==0 else "2")
                        np.testing.assert_allclose(a,ref[key+"_response"],rtol=.0003,atol=2e-7)
                del net
                print(stamp(),seed,target,"ordinary paths verified",pace.maximum,round(pace.rest,1),flush=True)
            del views
            pack(file,rows,dict(**conf,seed=seed,peak=pace.maximum,rest=pace.rest))
        result.extend(summarize(seed,rows))
    df=save("amplitude",result)
    print(df[(df.seed==SEEDS[0]) & (df.group=="pair")].to_string(index=False))
    write(DEST/"checks.json",dict(**conf,at=stamp(),archives=[digest(DEST/(str(s)+".npz")) for s in SEEDS]))


if __name__=="__main__":
    with threadpool_limits(b.R["threads"]):
        run()
