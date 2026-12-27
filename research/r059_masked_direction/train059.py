"""Train on random directions and ordinary chips only. No decision model is loaded."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from core059 import (
    DEV, OUT, D, T, N, INFO, check, source, setup, hidden, obscure, features, haar, groups, queries,
    ContextNet, estimate, block_rows, linear_features, sample, signature, digest, write, read, paced,
)

PATH = OUT/"fit.pt"
META = OUT/"fit.json"


def reload():
    meta = read(META)
    check(meta["model"]==digest(PATH) and meta["source"]==signature("train059.py"), "weights")
    state = torch.load(PATH, map_location=DEV, weights_only=True)
    model = ContextNet().to(DEV)
    model.load_state_dict(state["params"], strict=True)
    return model.requires_grad_(False).eval(), state["linear"]


def design(x, mask):
    # Construct the context and fixed target through independent paths.
    ctx = features(obscure(x,mask), mask)
    target = block_rows(haar(x),mask)
    return ctx, target


@torch.no_grad()
def linear_fit(x, pattern, pace):
    """For uniform unit queries E[sign(d.q)*q]=d/(2|d|). Thus fit the linear response to 1.5*d/|d|."""
    xtx, xty = [], []
    for i, block in enumerate(x.split(T["batch"])):
        with paced(pace):
            groups0 = (torch.arange(len(block), device=DEV)+i*T["batch"])%N["groups"]
            mask = hidden(groups0,pattern)
            a, target = design(block, mask)
            h = linear_features(a, mask).double()
            y = F.normalize(target.double(), dim=1)*1.5
            xtx.append(h.T@h)
            xty.append(h.T@y)
    lhs = sum(xtx)
    return torch.linalg.solve(lhs+T["linear_ridge"]*torch.eye(len(lhs),device=DEV),sum(xty)).float()


@torch.no_grad()
def validate_predictor(net, linear, dev, pace):
    net.eval()
    g = torch.Generator(device=DEV).manual_seed(T["seed"]+10)
    q = queries(T["dev_queries"], DEV,g)
    truth, outputs = [], {"zero":[],"linear":[], "network":[]}
    for i, block in enumerate(dev.split(T["batch"])):
        with paced(pace):
            gid = (torch.arange(len(block),device=DEV)+T["batch"]*i)%N["groups"]
            mask = hidden(gid, groups(DEV))
            ctx, target = design(block, mask)
            y = (target@q.T).sign()
            truth.append(y.cpu())
            outputs["zero"].append(torch.zeros_like(y).cpu())
            outputs["linear"].append(((linear_features(ctx,mask)@linear)@q.T).clamp(-1,1).cpu())
            outputs["network"].append(estimate(block_rows(net(ctx),mask),q).cpu())
    y = torch.cat(truth)
    rows = {}
    for k, chunks in outputs.items():
        raw = torch.cat(chunks)
        rows[k] = dict(mse=float((y-raw).square().mean()), nonzero=int((y!=0).sum()),
                       accuracy=float((raw[y!=0].sign()==y[y!=0]).float().mean()) if k!="zero" else None)
    return rows


def run():
    setup()
    d = source()
    pace = d.Pace()
    start = time.perf_counter()
    train, fit_idx, fit_s = sample(d, "fit", D["train"],D["seed"])
    dev, dev_idx, dev_s = sample(d, "dev",D["dev"],D["seed"]+1)
    check(not set(fit_s)&set(dev_s),"fit/dev overlap")
    print("ordinary images",len(train),len(dev),flush=True)
    train,dev = [torch.from_numpy(a).to(DEV) for a in (train, dev)]
    net = ContextNet().to(DEV)
    rng = torch.Generator(device=DEV).manual_seed(T["seed"]+1)
    batch, w = T["batch"], T["crop"]
    opt = torch.optim.AdamW(net.parameters(),lr=T["lr"],weight_decay=T["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T["steps"],eta_min=T["lr_end"])
    patterns = groups(DEV)
    linear = linear_fit(train,patterns,pace)
    track = []
    cpu = np.random.default_rng(T["seed"])
    net.train()
    for i in range(T["steps"]):
        with paced(pace):
            r,c = cpu.integers(0,N["grid"]-w+1,size=2)
            ix = torch.randint(len(train),(batch,),device=DEV,generator=rng)
            x = train[ix,:,2*r:2*(r+w),2*c:2*(c+w)]
            mask = hidden(torch.randint(N["groups"],(batch,),device=DEV,generator=rng),
                          patterns[r:r+w,c:c+w])
            context, goal = design(x,mask)
            q = queries(T["directions"],DEV,rng)
            expected = estimate(block_rows(net(context), mask),q)
            loss = F.mse_loss(expected, (goal@q.T).sign())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i==0 or (i+1)%T["print_every"]==0:
                check(torch.isfinite(loss).item(),"loss")
                track.append([i+1,float(loss.detach())])
                print("step",track[-1], "peak",pace.maximum,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    dev_metrics = validate_predictor(net,linear,dev,pace)
    torch.save(dict(params=net.state_dict(),linear=linear),PATH)
    write(META, dict(source=signature("train059.py"),dataset=INFO["digest"], model=digest(PATH),
                     parameters=sum(p.numel() for p in net.parameters()),fit=fit_idx.tolist(),dev=dev_idx.tolist(),
                     nscenes=[len(fit_s),len(dev_s)], track=track, dev_stats=dev_metrics, peak=pace.maximum,
                     seconds=time.perf_counter()-start, torch=str(torch.__version__), device=torch.cuda.get_device_name()))
    net2, lin2 = reload()
    check(torch.equal(lin2, linear) and all(torch.equal(v,net2.state_dict()[k]) for k,v in net.state_dict().items()),
          "reload")
    print("dev", dev_metrics,"seconds", round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    run()
