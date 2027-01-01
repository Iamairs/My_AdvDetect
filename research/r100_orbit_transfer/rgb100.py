"""Same normal detail field as r098. RGB shares weights, coefficients and speed law."""
import time
import copy
from base100 import (T, OUT, DEV, setup, np, torch, Source, field, check, write, save,
                     paced, digest, hash_array, signature, checked_source)

DEST = OUT/"cifar10"


def planes(x):
    return torch.from_numpy(x).to(DEV).flatten(0,1).unsqueeze(1)


def fit():
    setup()
    code = signature()
    check(not (DEST/"training.json").exists(),"fixed normal network")
    DEST.mkdir(exist_ok=True,parents=True)
    src = Source("cifar10")
    fit_x,_ = src.images("fit")
    dev_x,_ = src.images("dev")
    check(len(fit_x)==T["fit"] and len(dev_x)==T["dev"],"fit count")
    for name in src.spec["targets"]:
        _,ref = checked_source(src,name)
        check(ref["fit"]["pixels"]==hash_array(fit_x),"feature fit pixels")
    x,dev = planes(fit_x),planes(dev_x)
    dct = field.F.conv2d(x,field.basis(),stride=4)
    # As in r098, one mean and population SD per DCT mode, shared across all RGB planes.
    sd,mu = torch.std_mean(dct.double(),dim=(0,2,3),correction=0)
    check(sd.min().item()>T["minimum_sd"],"degenerate DCT scale")
    stats = dict(dct_mu=mu.cpu().numpy(),dct_sd=sd.cpu().numpy())
    print("CIFAR-10",len(fit_x),len(dev_x),"detail scales *255",np.round(stats["dct_sd"][-4:]*255,3))
    torch.manual_seed(T["seed"])
    net = field.Field(stats).to(DEV)
    train,val = net.decompose(x),net.decompose(dev)
    torch.testing.assert_close(net.compose(val),dev,atol=2.e-6,rtol=2.e-6)
    opt = torch.optim.Adam(net.parameters(),lr=T["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T["epochs"])
    history,best,start = [],np.inf,time.monotonic()
    for epoch in range(1,T["epochs"]+1):
        net.train()
        total = 0.
        for i in torch.randperm(len(train),device=DEV).split(T["batch_planes"]):
            with paced(src.pace):
                opt.zero_grad(set_to_none=True)
                score = net(train[i]).mean()
                score.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),T["grad_norm"],error_if_nonfinite=True)
                opt.step()
                total += score.item()*len(i)
        schedule.step()
        net.eval()
        with torch.no_grad():
            loss = sum(net(b).sum().item() for b in val.split(T["batch_planes"]))/len(val)
        check(np.isfinite(loss),"NLL")
        if loss<best:
            best,chosen,state = loss,epoch,copy.deepcopy(net.state_dict())
        print(epoch,round(total/len(train),5),round(loss,5),round(time.monotonic()-start),"s",flush=True)
        history.append(dict(epoch=epoch,train=total/len(train),dev=loss))
    net.load_state_dict(state)
    with torch.no_grad():
        ctx = net.context(val[:,:12])
        z = net.encode(val[:,12:],ctx)
        t = field.tensor(np.pi/2)
        zp = net.encode(net.decode(field.turn(z,t),ctx),ctx)
        inv = net.decode(field.turn(zp,-t),ctx)
        rec = net.compose(torch.cat((val[:,:12],inv),1))
        err = float((rec-dev).abs().max())
        density = float((net.energy(zp,ctx)-net.energy(z,ctx)).abs().max())
        check(max(err,density)<T["max_roundtrip"],"inverse or conservation")
    save(DEST/"training.csv",history)
    torch.save({k:v.cpu() for k,v in state.items()},DEST/"field.pt")
    np.savez_compressed(DEST/"stats.npz",**stats)
    check(code==signature(),"training signature")
    files = {k:digest(DEST/k) for k in ("training.csv","field.pt","stats.npz")}
    write(DEST/"training.json",dict(code=code,files=files,source=src.identity,epoch=chosen,
          fit=hash_array(fit_x),dev=hash_array(dev_x),inverse=err,density=density,
          parameters=sum(p.numel() for p in net.parameters()),torch=str(torch.__version__)))
    print("chosen",chosen,err,density)


if __name__=="__main__":
    fit()
