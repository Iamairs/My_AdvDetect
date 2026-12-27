"""Small factorial ablation. Seeds share initialization, pair order, nuisance draws and rounding."""
import time
import os

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from base061 import setup, check, read, write, digest, identity, DEV, paced
from model061 import N, T, ImageScore, objective
from split061 import WORK, fit_data


def all_models():
    for seed in T["seeds"]:
        for name in N["branches"]:
            for strength in N["ranking"]:
                yield seed,name,strength


def key(seed, mode, weight):
    return f"{mode}_{'rank' if weight else 'bce'}_{seed}"


def schedule(n, n_negs, seed):
    rng = np.random.default_rng(seed)
    shape = (T["steps"],T["batch_pairs"])
    # Sample whole pairs, use each pair once per shuffled cycle.
    idx = np.concatenate([rng.permutation(n) for _ in range(int(np.ceil(np.prod(shape)/n)))])
    return idx[:np.prod(shape)].reshape(shape),rng.integers(n_negs,size=shape),(
        rng.random(size=shape)<T["quantization_probability"])


def train(fields, pace, seed, mode, weight):
    name = key(seed,mode,weight)
    dest = WORK/"weights"/(name+".pt")
    dest.parent.mkdir(exist_ok=True,parents=True)
    side = dest.with_suffix(".json")
    sig = dict(inputs=digest(WORK/"fit_inputs.json"),
               sources=identity("model061.py","split061.py","network.yaml","train061.py"),
               seed=seed,mode=mode,rank=weight)
    if side.is_file():
        previous = read(side)
        check(all(previous[k]==v for k,v in sig.items()) and digest(dest)==previous["sha256"], name)
        print("verified",name,flush=True)
        return
    start = time.monotonic()
    torch.manual_seed(seed)
    model = ImageScore(mode).to(DEV)
    opt = torch.optim.AdamW(model.parameters(),lr=T["lr"],weight_decay=T["decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T["steps"],eta_min=T["end_lr"])
    indices = schedule(len(fields["clean"]),fields["nuisance"].size(1),seed)
    order, kinds, quant = [torch.as_tensor(u,device=DEV) for u in indices]
    log, stats = [],[]
    for step in range(T["steps"]):
        with paced(pace):
            p = order[step]
            x = torch.cat([fields["clean"][p],fields["nuisance"][p,kinds[step]],
                           fields["positive"][p],fields["strict"][p]],1)
            x = torch.where(quant[step,:,None,None,None,None], (x*255).round()/255,x)
            out = model(x.flatten(0,1)).view(x.shape[:2])
            loss, row = objective(out,weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(),T["grad_clip"],error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            stats.append(row)
        time.sleep(T["cooldown"])
        if (step+1)%T["log_every"]==0 or step+1==T["steps"]:
            bce,rank,win = torch.stack(stats).mean(0).tolist()
            log.append(dict(step=step+1,bce=bce,rank=rank,win=win))
            stats.clear()
    tmp = dest.with_suffix(".tmp")
    torch.save(model.cpu().state_dict(), tmp)
    os.replace(tmp,dest)
    write(side,dict(sig,log=log,sha256=digest(dest),peak=pace.maximum,
                    elapsed=time.monotonic()-start,parameters=sum(a.numel() for a in model.parameters())))
    print(name, "last window", "bce",round(bce,4),"rank",round(rank,4),"win",round(win,3),
          "peak",pace.maximum,"sec",round(time.monotonic()-start,1),flush=True)


def restore(args,device=DEV):
    dest = WORK/"weights"/(key(*args)+".pt")
    meta = read(dest.with_suffix(".json"))
    check(meta["sha256"]==digest(dest) and meta["inputs"]==digest(WORK/"fit_inputs.json")
          and meta["sources"]==identity("model061.py","split061.py","network.yaml","train061.py")
          and (meta["seed"],meta["mode"],meta["rank"])==args,"weight identity")
    net = ImageScore(args[1])
    net.load_state_dict(torch.load(dest,map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False).to(device)


def main():
    setup()
    d, inputs = fit_data()
    d.P["thermal"] = T["thermal"].copy()
    pace = d.Pace()
    fields = {k:torch.from_numpy(v).to(DEV) for k,v in inputs.items()}
    print({k:tuple(v.size()) for k,v in fields.items()},flush=True)
    for args in all_models():
        train(fields,pace,*args)


if __name__=="__main__":
    main()
