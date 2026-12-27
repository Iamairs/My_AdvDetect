"""Use disjoint subregions as context and target. No classifier access or image translation."""
import copy
import time
import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from core059 import (
    HERE, OUT, DEV, D, N, setup, source, check, signature, digest, sample, read, write, paced,
)
from pilot059 import SCORES, report
from arrange059 import images, B as ARCHIVE
import pilot059

J = yaml.safe_load((HERE/"shared.yaml").read_text(encoding="utf-8"))
S, T = J["synthetic"], J["train"]
ART = OUT/"shared"
METHODS = ["learned", "random", "products", "energy", "permuted", "rounded"]


def regions(x):
    n = len(x)
    k = J["regions"]
    h = x.shape[-1]//k
    return x.view(n,1,k,h,k,h).permute(0,2,4,1,3,5).reshape(n*k*k,1,h,h)


def summarize(h, n):
    """Remove each tile's content mean. Only matched coordinates cross tile boundaries."""
    p = J["period"]
    m, c, a, b = h.shape
    check(a%p==b%p==0 and m==n*J["regions"]**2, "uniform phase occupancy")
    z = h.reshape(m,c,a//p,p,b//p,p).mean((2,4)).flatten(2)
    z = z-z.mean(2, keepdim=True)
    return z.reshape(n,-1,c*p*p)


def agreement(z):
    """Exact average leave-one-out cross term for zero-mean embeddings."""
    predicted = (z.sum(1,keepdim=True)-z)/(z.shape[1]-1)
    return (predicted*z).mean((1,2))


def permute_cells(z, shifts):
    n, r, f = z.shape
    p = J["period"]**2
    x = z.view(n,r,f//p,p)
    j = (torch.arange(p,device=z.device)[None,None,None,:]+shifts[...,None,None])%p
    return torch.gather(x,3,j.expand_as(x)).reshape_as(z)


class TraceNet(nn.Module):
    """All convolutions have stride one and valid support, without position tags or padding."""
    def __init__(self):
        super().__init__()
        k,c = J["kernel"],J["channels"]
        self.front = nn.Conv2d(1,c,k,bias=False)
        self.local = nn.Sequential(nn.SiLU(),nn.Conv2d(c,c,3),nn.SiLU(),
                                   nn.Conv2d(c,J["features"],3),nn.Tanh())

    def forward(self,x):
        h = regions(x)
        w = self.front.weight
        v = (w-w.mean((2,3),keepdim=True))
        h = F.conv2d(h,v)
        # A scale estimate computed only within this tile. No normalization across chips.
        h = h/torch.sqrt(h.square().mean((2,3),keepdim=True)+S["eps"])
        return summarize(self.local(h),len(x))


def products(x):
    """Fixed lag products. Same tiles, target positions and leave-one-out rule."""
    h = regions(x)[:,0]
    b = J["margin"]
    w = h.shape[-1]-2*b
    values = []
    for y,z in ((0,1),(1,0)):
        diff = h.diff(dim=2 if z else 1)
        diff = diff/torch.sqrt(diff.square().mean((1,2),keepdim=True)+S["eps"])
        for lag in range(1,b):
            u,v = b+lag*y,b+lag*z
            values.append(diff[:,b:b+w,b:b+w]*diff[:,u:u+w,v:v+w])
    return summarize(torch.stack(values,1),len(x))


def synthetic(x):
    """Generate generic correlated measurements without any model, label or attack example."""
    n = len(x)
    r = lambda: torch.rand(n,1,1,1,device=x.device)
    g = torch.randn(n,4,4,device=x.device)
    a = F.normalize(torch.eye(4,device=x.device)[None]+g*S["correlation"],dim=-1)
    u = torch.randn_like(x)
    v = F.pixel_unshuffle(u,2)
    y = F.pixel_shuffle((a@v.flatten(2)).view_as(v),2)
    signed = r()<S["signed_probability"]
    y = torch.where(signed,y.sign(),y)
    u = torch.where(signed,u.sign(),u)
    lo,hi = S["sigma_255"]
    amplitude = ((hi-lo)*r()+lo)/255
    base = x+x*torch.randn_like(x)*r()*S["relative"]
    def view(z):
        return ((base+amplitude*z).clamp(0,1)*255).round()/255
    return view(y),view(u)


def train(chips, pace):
    torch.manual_seed(J["seed"])
    net = TraceNet().to(DEV)
    random = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=T["lr"],weight_decay=T["decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T["steps"],eta_min=T["last"])
    trace = []
    for i in range(1,T["steps"]+1):
        with paced(pace):
            block = chips[torch.randint(len(chips),(T["batch"],),device=DEV)]
            matched, iid = synthetic(block)
            z, w, control = net(torch.cat((matched,iid,block))).chunk(3)
            # Prediction gain normalized by the variability of the hidden targets.
            # No target features enter their own leave-one-tile-out predictor.
            def gain(v):
                return agreement(v)/(v.square().mean((1,2))+S["eps"])
            yes, no, clean = gain(z),gain(w),gain(control)
            loss = -yes.mean()+0.5*(no.mean()+clean.mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i==1 or i%T["report"]==0:
                rec = dict(step=i,loss=float(loss.detach()), yes=float(yes.detach().mean()),
                           no=float(no.detach().mean()), clean=float(clean.detach().mean()))
                trace.append(rec)
                print(rec,pace.maximum,flush=True)
    return net.eval().requires_grad_(False),random,trace


def score(v):
    return agreement(v)/(v.square().mean((1,2))+S["eps"])


@torch.no_grad()
def forecast(x,model,random,pace,shift):
    rows = []
    for chips in torch.from_numpy(x).split(T["batch"]):
        with paced(pace):
            batch = chips.to(DEV)
            z = model(batch)
            stats = dict(learned=score(z), random=score(random(batch)), products=score(products(batch)),
                         energy=z.square().mean((1,2)),permuted=score(permute_cells(z,shift)),
                         rounded=score(model((batch*255).round()/255)))
            rows.append({k:v.cpu().numpy() for k,v in stats.items()})
    return {k:np.concatenate([r[k] for r in rows]) for k in METHODS}


def main():
    setup()
    start = time.perf_counter()
    ART.mkdir(exist_ok=True,parents=True)
    check(digest(SCORES)==ARCHIVE["panel_sha"],"small panel")
    meta = read(SCORES.with_suffix(".json"))
    d = source()
    pace = d.Pace()
    records = d.read_pack(SCORES)
    a,ix,_ = sample(d,"fit",D["train"],D["seed"])
    b,j,_ = sample(d,"dev",D["dev"],D["seed"]+1)
    old = read(OUT/"fit.json")
    check(np.array_equal(ix,old["fit"]) and np.array_equal(j,old["dev"]),"scope")
    model,random,trace=train(torch.from_numpy(a).to(DEV),pace)
    torch.save(dict(model=model.state_dict(),random=random.state_dict()),ART/"model.pt")
    shifts = np.random.default_rng(J["seed"]).permutation(np.arange(J["regions"]**2)%J["period"]**2)
    shifts = torch.as_tensor(shifts,device=DEV)[None]
    dev = torch.from_numpy(b).to(DEV)
    left,right=synthetic(dev)
    checks = {}
    for name,m in (("net",model),("fixed",random)):
        with torch.no_grad(),paced(pace):
            pos,neg=[score(m(v)) for v in (left,right)]
            checks[name] = dict(paired=int((pos>neg).sum()),n=len(dev),yes=float(pos.mean()),no=float(neg.mean()))
    print("matched control",checks,flush=True)
    out = {k:records[k] for k in ("ids","label","fold","scene","tag","success")}
    out.update({k:np.full(len(out["tag"]),np.nan) for k in METHODS})
    for tag,mask,x in images(d,records,meta):
        for key,v in forecast(x,model,random,pace,shifts).items():
            out[key][mask] = v
    check(all(np.isfinite(out[m]).all() for m in METHODS),"finite")
    info = dict(source=signature("shared.yaml","shared059.py","pilot059.py","arrange059.py"),
                input=ARCHIVE["panel_sha"],seed=J["seed"],trace=trace,training=ix.tolist(),dev=j.tolist(),
                parameters=sum(p.numel() for p in model.parameters()),checks=checks,
                weights=digest(ART/"model.pt"),seconds=time.perf_counter()-start,peak=pace.maximum)
    d.store_pack(ART/"scores.npz",out,info)
    pilot059.METHODS = METHODS
    report(out).to_csv(ART/"precheck.csv",encoding="utf-8",index=False)
    print("elapsed",info["seconds"])


if __name__=="__main__":
    main()
