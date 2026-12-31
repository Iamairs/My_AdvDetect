"""只用正常图训练投影头、算配对和锁定阈值。"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from features import (P, OUT, HERE, TRAIN, DEV, CFG, TARGET, SEEDS, b, load, digest, read,
                      write, cutoff, check, data, stamp, Pace, CACHE, pack, identity)

T = P["train"]
LOCK = OUT / "frozen.json"
WEIGHTS = OUT / "heads.pt"


def binding():
    return dict(code={name:digest(HERE/name) for name in ["features.py","fit.py","protocol.yaml"]},
                normal={tag:digest(CACHE/(tag+".npz")) for tag in TRAIN}, weights=digest(WEIGHTS))


def verify():
    info = read(LOCK)
    check(info["binding"]==binding(), "different training run")
    return info


def gpu(a):
    return torch.as_tensor(a, device=DEV, dtype=torch.float32)


class Head(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim,T["width"]),nn.SiLU(),
                                 nn.Linear(T["width"],T["projection"]))
        self.register_buffer("center",torch.zeros(dim))
        self.register_buffer("scale",torch.ones(dim))

    def adapt(self, x):
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0).clamp_min(T["std_floor"]))

    def forward(self,x):
        return F.normalize(self.net((x-self.center)/self.scale),dim=1)


def make(g,name):
    return nn.ModuleList([Head(g[k].shape[1]) for k in P["methods"][name]]).to(DEV)


def pairing(g,seed,sham):
    y,sc = g["label"],g["scene"]
    p = np.arange(len(y))
    if sham:
        rng = np.random.default_rng(seed)
        for cls in np.unique(y):
            ii = np.flatnonzero(y==cls)
            # 一一交换，杜绝本图及同场景作伪正例。
            for _ in range(100000):
                jj = rng.permutation(ii)
                if (sc[ii]!=sc[jj]).all():
                    p[ii] = jj
                    break
            else:
                raise ValueError("no derangement")
    np.testing.assert_array_equal(y,y[p])
    same = y[:,None]==y[None,:]
    allowed = same & (sc[:,None]!=sc[p][None,:])
    np.fill_diagonal(allowed,True)
    return p,torch.as_tensor(~allowed,device=DEV)


def train(g,name,seed,pace):
    torch.manual_seed(seed)
    model = make(g,name)
    p,mask = pairing(g,seed,name=="shuffled")
    x,y = [gpu(g[k]) for k in P["methods"][name]]
    y = y[p]
    model[0].adapt(x)
    model[1].adapt(y)
    opt = torch.optim.AdamW(model.parameters(),lr=T["lr"],weight_decay=T["decay"])
    target = torch.arange(len(x),device=DEV)
    loss0 = None
    for i in range(T["steps"]):
        if i % T["check_every"] == 0:
            torch.cuda.synchronize()
            pace()
        logits = (model[0](x) @ model[1](y).T) / T["temperature"]
        logits = logits.masked_fill(mask,-torch.inf)
        loss = (F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))/2
        if i==0:
            loss0 = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    check(torch.isfinite(loss).item(),name)
    return model.eval().requires_grad_(False),[loss0,loss.item()]


def ridge(g):
    x,y = gpu(g["middle"]).double(),gpu(g["signed"]).double()
    mx,my = x.mean(0),y.mean(0)
    scale = x.std(0).clamp_min(T["std_floor"])
    x = (x-mx)/scale
    w = torch.linalg.solve(x.T@x+T["ridge"]*torch.eye(x.shape[1],device=DEV,dtype=x.dtype),x.T@(y-my))
    return mx,scale,my,w


def indices(g,sd):
    i,j = np.triu_indices(len(g["label"]),1)
    ok = (g["label"][i]==g["label"][j]) & (g["scene"][i]!=g["scene"][j])
    i,j = i[ok],j[ok]
    yield "same_class",i,j
    good = g["label"]==g["pred"]
    z = g["simple"]/sd
    ok = good[i] & good[j] & (np.abs(z[i]-z[j]).max(1)<=P["pair_caliper"])
    yield "matched",i[ok],j[ok]


def pair_stats(g,sd,u,v):
    sim = (u @ v.T).cpu().numpy()
    diag = sim.diagonal()
    for rule,i,j in indices(g,sd):
        if not len(i):
            continue
        advantage = (diag[i]+diag[j]-sim[i,j]-sim[j,i])*.5
        yield dict(rule=rule,pairs=len(i),images=len(np.unique(np.r_[i,j])),
                   accuracy=((advantage>0)+0.5*(advantage==0)).mean(),
                   similarity_gap=advantage.mean())


@torch.inference_mode()
def score(g,models,r,pace,split=None,sd=None):
    pairs=[]
    out={k:g[k] for k in [*P["baselines"],"label","ids","scene","pred","fold"] if k in g}
    mx,scale,my,w = r
    prediction = ((gpu(g["middle"]).double()-mx)/scale)@w+my
    out["ridge"] = ((prediction-gpu(g["signed"]).double())**2).mean(1).cpu().numpy()
    for (name,seed),heads in models.items():
        pace()
        u,v = [head(gpu(g[key])) for head,key in zip(heads,P["methods"][name])]
        out[f"{name}_{seed}"] = (1-(u*v).sum(1)).cpu().numpy()
        if split:
            pairs.extend(dict(split=split,method=name,seed=seed,**s) for s in pair_stats(g,sd,u,v))
    return out,pairs


def names():
    return [*P["baselines"],"ridge",*[f"{k}_{seed}" for k in P["methods"] for seed in P["seeds"]]]


def limits(row):
    x = {}
    for k in names():
        values = row[k]
        check(np.isfinite(values).all(),k)
        # 两折互校。另将所有方法对齐到同样数量的普通误报，供事后比较。
        cap = int(len(values)*P["alpha"])
        x[k] = dict(same=float(np.sort(values)[-cap-1]),**{
            str(t):cutoff(values[row["fold"]!=t],P["alpha"]) for t in P["folds"]})
    return x


def reload_heads():
    verify()
    obj = torch.load(WEIGHTS,weights_only=True,map_location=DEV)
    g = load("fit")
    models = {}
    for k,state in obj["models"].items():
        net = make(g,k[0])
        net.load_state_dict(state)
        models[k] = net.eval().requires_grad_(False)
    return models,obj["ridge"]


def run():
    b.setup()
    if LOCK.exists():
        verify()
        return
    check(DEV=="cuda" and torch.cuda.is_available(),"GPU")
    pace = Pace(data())
    pace.queue = OUT/"temperature.json"
    g,dev,normal = [load(k) for k in TRAIN]
    scenes = [set(a["scene"]) for a in [g,dev,normal]]
    check(sum(map(len,scenes))==len(set.union(*scenes)),"leakage")
    check(not set(normal["scene"][normal["fold"]==1]) & set(normal["scene"][normal["fold"]==2]),"calibration")
    models,stats = {},{}
    for k in P["methods"]:
        for seed in P["seeds"]:
            models[k,seed],stats[f"{k}_{seed}"] = train(g,k,seed,pace)
            print(stamp(),k,seed,stats[f"{k}_{seed}"],flush=True)
    r = ridge(g)
    torch.save(dict(models={k:n.state_dict() for k,n in models.items()},ridge=r),WEIGHTS)
    pairs = []
    for split,a in zip(TRAIN,[g,dev,normal]):
        row,extra = score(a,models,r,pace,split,g["simple"].std(0))
        pairs += extra
    df = pd.DataFrame(pairs)
    df.to_csv(OUT/"pairing.csv",encoding="utf-8",index=False)
    print(df.groupby(["split","method","rule"]).accuracy.mean().unstack().round(4))
    pack(OUT/"scores/normal.npz",row,identity("normal"))
    write(LOCK,dict(at=stamp(),binding=binding(),loss=stats,limits=limits(row),
                    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),peak=pace.maximum,
                    dataset=CFG["dataset_sha"],model=CFG["targets"][TARGET]["sha"],
                    reflection=CFG["training"]["archived"][SEEDS[0]]))
    print("frozen",digest(LOCK))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
