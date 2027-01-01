"""Fit and select the invertible detail network only on source normal images."""
import copy
import time
from field98 import (P, T, OUT, DEV, torch, np, tensor, write, check, digest, save, normal,
                     inputs, archive, old, Field, prepare, statistics, signature, turn, paced)


def fit():
    check(not (OUT/"training.json").exists(),"trained")
    OUT.mkdir(parents=True, exist_ok=True)
    code = signature()
    torch.manual_seed(T["seed"])
    d = old.reader()
    pace, inv = d.Pace(), archive.inventory()
    x, m = normal(d,"fit",inv)
    dev, val = normal(d,"dev",inv)
    check(not set(m["scene"]) & set(val["scene"]),"overlap")
    par = {**prepare(),**statistics(x)}
    field = Field(par).to(DEV)
    fit = field.decompose(tensor(x))
    test = field.decompose(tensor(dev))
    torch.testing.assert_close(field.compose(test),tensor(dev),atol=2.e-6,rtol=2.e-6)
    print("RMS of each moving mode", np.round(par["dct_sd"][-4:]*255,2))
    opt = torch.optim.Adam(field.parameters(),lr=T["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T["epochs"])
    start, history, best = time.monotonic(), [], np.inf
    for epoch in range(1,T["epochs"]+1):
        field.train()
        total = 0.
        for ids in torch.randperm(len(fit),device=DEV).split(T["batch"]):
            with paced(pace):
                opt.zero_grad(set_to_none=True)
                err = field(fit[ids]).mean()
                err.backward()
                torch.nn.utils.clip_grad_norm_(field.parameters(),T["max_norm"],error_if_nonfinite=True)
                opt.step()
                total += err.item()*len(ids)
        schedule.step()
        field.eval()
        with torch.no_grad():
            value = sum(field(chunk).sum().item() for chunk in test.split(T["batch"]))/len(test)
        check(np.isfinite(value),"likelihood")
        if value < best:
            best, chosen, state = value, epoch, copy.deepcopy(field.state_dict())
        print(epoch,"dev",round(value,5),"fit",round(total/len(fit),5),"seconds",round(time.monotonic()-start,1))
        history.append(dict(epoch=epoch, fit=total/len(fit), dev=value))
    field.load_state_dict(state)
    rows = []
    with torch.no_grad():
        for chunk in test.split(T["batch"]):
            with paced(pace):
                ctx = field.context(chunk[:,:12])
                z = field.encode(chunk[:,12:],ctx)
                t = tensor(np.pi/2)
                moving = field.decode(turn(z,t),ctx)
                after = field.encode(moving,ctx)
                back = field.decode(turn(after,-t),ctx)
                restored = field.compose(torch.cat((chunk[:,:12],back),1))
                error = (field.energy(z,ctx)-field.energy(after,ctx)).abs()
                rows.append([float(error.max()),float((restored-field.compose(chunk)).abs().max()),
                            float(z.square().mean())])
        stats = np.asarray(rows)
        check(stats[:,:2].max() < P["max_log_error"],"inversion or log density")
    save(OUT/"training.csv",history)
    np.savez_compressed(OUT/"params.npz",**par)
    torch.save({k:v.cpu() for k,v in state.items()},OUT/"field.pt")
    check(code == signature(),"training code changed")
    files = {k:digest(OUT/k) for k in ("params.npz","field.pt","training.csv")}
    write(OUT/"training.json",dict(code=code,files=files,epoch=chosen,
          log_error=float(stats[:,0].max()),inverse=float(stats[:,1].max()),
          parameters=sum(p.numel() for p in field.parameters()),weight=archive.P["weight_sha"],
          torch=str(torch.__version__),device=torch.cuda.get_device_name()))
    print("chosen",chosen,"conservation, inverse, latent ms",stats[:,:2].max(0),stats[:,2].mean())


if __name__ == "__main__":
    fit()
