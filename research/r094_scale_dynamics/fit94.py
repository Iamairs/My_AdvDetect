"""Train the normal-response predictor, then freeze it and all cutoffs."""
import copy
import time
from scale94 import (np, torch, T, DEVICE, OUT, load_normal, Predict, errors, normalize, score,
                     prepare, signature, write, save, check, digest, calibrate)


def train(par, obs):
    torch.manual_seed(T["seed"])
    torch.use_deterministic_algorithms(True)
    net = Predict().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=T["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["final_lr"])
    x, val = (torch.as_tensor(normalize(obs[k], par), dtype=torch.float32, device=DEVICE)
              for k in ("fit", "dev"))

    def loss(data):
        return (data[:, 1:]-net(data)[:, 1:]).square().mean()

    start, history, best = time.monotonic(), [], np.inf
    for epoch in range(1, T["epochs"]+1):
        net.train()
        total = 0.
        for ids in torch.randperm(len(x)).split(T["batch"]):
            opt.zero_grad(set_to_none=True)
            err = loss(x[ids])
            err.backward()
            opt.step()
            total += err.item()*len(ids)
        schedule.step()
        net.eval()
        with torch.no_grad():
            mse = sum(loss(b).item()*len(b) for b in val.split(T["batch"]))/len(val)
        history.append(dict(epoch=epoch, fit=total/len(x), dev=mse))
        if mse < best:
            best, chosen, state = mse, epoch, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 4 == 0:
            print(epoch, round(total/len(x), 5), round(mse, 5), round(time.monotonic()-start, 1))
    net.load_state_dict(state)
    save(OUT/"training.csv", history)
    torch.save({k: v.cpu() for k, v in state.items()}, OUT/"predictor.pt")
    return net.eval().requires_grad_(False), chosen


def fit():
    check(not (OUT/"lock.json").exists(), "frozen predictor exists")
    code = signature(True)
    obs = load_normal()
    par = prepare(obs["fit"])
    net, chosen = train(par, obs)
    print("chosen", chosen, "parameters", sum(p.numel() for p in net.parameters()))
    for k, vals in errors(net, par, obs["dev"]).items():
        par["dev_"+k] = vals.mean(0)
        print(k, "dev errors", np.round(par["dev_"+k], 4))
    np.savez_compressed(OUT/"params.npz", **par)
    source = {}
    for k in ("dev", "cal17"):
        names, values = score(net, par, obs[k])
        source[k] = values
        print(k, "GRU median", np.round(np.median(values[:, 1:9], axis=0), 3))
    np.savez_compressed(OUT/"source.npz", **source)
    files = {f: digest(OUT/f) for f in ("observations.json", "params.npz", "source.npz",
                                         "training.csv", "predictor.pt")}
    check(code == signature(True), "code changed while training")
    write(OUT/"lock.json", dict(files=files, code=code, epoch=chosen, methods=names,
                                cuts=calibrate(source["cal17"]).tolist(), torch=str(torch.__version__)))


if __name__ == "__main__":
    fit()
