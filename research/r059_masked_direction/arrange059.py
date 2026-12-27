"""Predict adjacency in a hidden detail arrangement. No classifier calls for training or scoring."""
import time

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from core059 import (
    P, HERE, DEV, OUT, D, source, setup, digest, hash_array, paced, sample, load_group, read, write,
    signature, validate, check, haar,
)
from pilot059 import SCORES, index, report
import pilot059

B = yaml.safe_load((HERE/"arrangement.yaml").read_text(encoding="utf-8"))
DIM = len(B["pairs"])*((1+B["detail"])**2-1)
NAMES = ["learned","coarse","linear","unconditional"]
ART = OUT/"arrangement"
WEIGHT = ART/"model.pt"


def regions(coeff):
    m, k, h, w = coeff.shape
    s = B["cells"]
    check(h==w and h%s==0,"shape")
    return coeff.reshape(m,k,h//s,s,w//s,s).permute(0,2,4,3,5,1).reshape(m,h//s,w//s,s*s,k)


def split(x):
    low = regions(F.avg_pool2d(x,2,2))
    high = regions(haar(x)*0.5)
    return low, high


def standardize(low, high):
    mean = low.mean(-2,keepdim=True)
    dc = low-mean
    ac = high-high.mean(-2,keepdim=True)
    floor = B["floor_255"]/255
    s = (dc.square().mean((-2,-1),keepdim=True)+floor**2).sqrt()
    t = (ac.square().mean((-2,-1),keepdim=True)+floor**2).sqrt()
    extra = torch.cat([torch.log1p(255*val) for val in (mean,s,t)],-1).squeeze(-2)
    return dc/s, ac/t, extra


def target(dc, ac):
    """Per region: directed neighbor products involving at least one detail component."""
    s = B["cells"]
    f = torch.cat([dc,ac],-1)
    side = f.reshape(*f.shape[:3],s,s,-1)
    outputs = []
    for dy,dx in B["pairs"]:
        x0, x1 = max(0,-dx),min(s,s-dx)
        a = side[..., :s-dy, x0:x1, :].flatten(-3,-2)
        b = side[..., dy:, x0+dx:x1+dx, :].flatten(-3,-2)
        prod = (a.transpose(-1,-2)@b)/a.shape[-2]
        outputs.append(prod.flatten(-2)[...,1:])
    return torch.cat(outputs,-1)


def summary(dc, ac, extra):
    # Order-free per-cell contrast moments, ordered low-frequency image, and local scales.
    moment = (ac.transpose(-1,-2)@ac)/ac.shape[-2]
    return torch.cat([dc.squeeze(-1),extra,moment.flatten(-2),ac.abs().mean(-2),
                      ac.pow(3).mean(-2),torch.ones_like(extra[...,:1])],-1)


class Neighbors(nn.Module):
    def __init__(self, use_set):
        super().__init__()
        k = B["width"]
        self.use_set = use_set
        if use_set:
            # Permutation-invariant bottleneck. No spatial code, even during training.
            self.set_encoder = nn.Sequential(nn.Linear(3,k),nn.SiLU(),nn.Linear(k,k),nn.SiLU())
        self.coarse = nn.Sequential(nn.Linear(B["cells"]**2+3,k),nn.SiLU(),nn.Linear(k,k))
        self.mix = nn.Sequential(nn.Conv2d(k*(2 if use_set else 1),k,1),nn.SiLU(),
                                 nn.Conv2d(k,k,3,padding=1),nn.SiLU(),nn.Conv2d(k,k,1))
        self.head = nn.Sequential(nn.SiLU(),nn.Linear(k,k),nn.SiLU(),nn.Linear(k,DIM))

    def forward(self,dc,ac,extra):
        h = self.coarse(torch.cat([dc.squeeze(-1),extra],-1))
        v = torch.cat([h,self.set_encoder(ac).mean(-2)],-1) if self.use_set else h
        out = self.mix(v.permute(0,3,1,2)).permute(0,2,3,1)
        return self.head(out+h)


def augment(x):
    noise = B["noise"]
    uniform = lambda: torch.rand(len(x),1,1,1,device=DEV)
    v = torch.randn_like(x)
    sigma = torch.where(uniform()<0.5,noise["max_gaussian_255"]/255,
                        noise["max_relative"]*x)
    y = torch.where(uniform()<noise["clean_probability"], x, x+sigma*v*uniform()).clamp(0,1)
    return torch.where(uniform()<noise["quantize_probability"],(y*255).round()/255,y)


def train(chips, pace):
    torch.manual_seed(B["seed"])
    models = nn.ModuleDict({k:Neighbors(k=="learned") for k in NAMES[:2]}).to(DEV)
    opt = torch.optim.AdamW(models.parameters(),lr=B["lr"],weight_decay=B["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,B["steps"],eta_min=B["lr_end"])
    trace, a, b = [], 0, 0
    for step in range(1,B["steps"]+1):
        with paced(pace):
            x = augment(chips[torch.randint(len(chips),(B["batch"],),device=DEV)])
            features = standardize(*split(x))
            goal = target(*features[:2])
            loss = {name:(model(*features)-goal).square().mean() for name,model in models.items()}
            opt.zero_grad(set_to_none=True)
            sum(loss.values()).backward()
            opt.step()
            schedule.step()
            u = summary(*features).flatten(0,2).double()
            a = a+u.T@u
            b = b+u.T@goal.flatten(0,2).double()
            if step==1 or step%B["report"]==0:
                stats = {k:float(v.detach()) for k,v in loss.items()}
                trace.append(dict(step=step,**stats))
                print("step",step,stats,"peak",pace.maximum,flush=True)
    coef = torch.linalg.solve(a+torch.eye(len(a),device=DEV)*B["ridge"],b).float()
    torch.save(dict(nets=models.state_dict(),linear=coef),WEIGHT)
    return models.eval().requires_grad_(False),coef,trace


@torch.inference_mode()
def forecast(x, models, coef, pace):
    rows = {k:[] for k in NAMES}
    losses = {k:[] for k in NAMES}
    for batch in torch.from_numpy(x).split(B["batch"]):
        with paced(pace):
            f = standardize(*split(batch.to(DEV)))
            y = target(*f[:2])
            pred = {name:v(*f) for name,v in models.items()}
            pred.update(linear=summary(*f)@coef,unconditional=torch.zeros_like(y))
            for name,v in pred.items():
                diff = y-v
                rows[name].append(diff.mean((1,2)).cpu().numpy())
                losses[name].append(diff.square().mean((1,2,3)).cpu().numpy())
    return ({k:np.concatenate(v).astype(float) for k,v in rows.items()},
            {k:float(np.concatenate(v).mean()) for k,v in losses.items()})


def images(d, records, meta):
    original = d.clean("normal")
    for tag in B["scope"]:
        if tag=="transfer":
            x = d.cached(D["source"],D["other"],original)
            a = d.subset(D["source"],D["other"])
        else:
            src = "normal" if tag in ("cal","wrong") else tag
            x,a = load_group(d,original,src)
        take = records["tag"]==tag
        ids = index(a, records["ids"][take])
        for k in ["ids","scene","fold","label"]:
            check(np.array_equal(a[k][ids],records[k][take]), (k,tag))
        small = np.array(x[ids])
        validate(small)
        check(hash_array(small)==meta["identity"][tag]["pixels"],tag)
        yield tag,take,small


def main():
    setup()
    ART.mkdir(parents=True,exist_ok=True)
    t0 = time.perf_counter()
    check(digest(SCORES)==B["panel_sha"],"pilot panel changed")
    meta = read(SCORES.with_suffix(".json"))
    d = source()
    pace = d.Pace()
    records = d.read_pack(SCORES)
    trainset, fit, _ = sample(d,"fit",D["train"],D["seed"])
    devset, dev, _ = sample(d,"dev",D["dev"],D["seed"]+1)
    previous = read(OUT/"fit.json")
    check(np.array_equal(fit,previous["fit"]) and np.array_equal(dev,previous["dev"]), "training IDs")
    models,coef,trace = train(torch.from_numpy(trainset).to(DEV), pace)
    ref, loss = forecast(devset,models,coef,pace)
    print("dev region error",loss,flush=True)
    normalization = {k:dict(mu=v.mean(0).tolist(),sd=v.std(0,ddof=1).clip(B["eps"]).tolist()) for k,v in ref.items()}
    data = {k:records[k] for k in ("ids","scene","success","label","tag","fold")}
    data.update({k:np.full(len(records["tag"]),np.nan) for k in NAMES})
    for tag,mask,x in images(d,records,meta):
        values,_ = forecast(x,models,coef,pace)
        for key,v in values.items():
            par = normalization[key]
            data[key][mask] = np.square((v-par["mu"])/par["sd"]).mean(1)
    check(all(np.isfinite(data[k]).all() for k in NAMES),"all rows")
    info = dict(source=signature("arrange059.py","arrangement.yaml","pilot059.py"), input=B["panel_sha"],
                steps=trace,seed=B["seed"],train=fit.tolist(),dev=dev.tolist(),model=digest(WEIGHT),
                parameters={k:sum(p.numel() for p in v.parameters()) for k,v in models.items()},
                normalization=normalization, loss=loss, peak=pace.maximum, seconds=time.perf_counter()-t0)
    d.store_pack(ART/"scores.npz",data,info)
    pilot059.METHODS=NAMES
    report(data).to_csv(ART/"precheck.csv",encoding="utf-8",index=False)
    print("elapsed",info["seconds"])


if __name__=="__main__":
    main()
