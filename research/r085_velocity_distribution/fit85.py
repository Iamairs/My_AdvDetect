"""Two independent normal-only diagnostics. No evaluation group is opened here."""
import copy
import shutil
import sys
import time
from common85 import (base, np, torch, P, H, T, K, W, F, TS, HERE, OUT, previous, check, save,
                      digest, write, signature, endpoints, displacement, ErrorScale, Transport,
                      original, trained)


def fit_model(name, model, n, fit_loss, dev_loss):
    start = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["min_lr"])
    history, best = [], float("inf")
    with torch.no_grad():
        initial = float(dev_loss())
    for e in range(1, T["epochs"]+1):
        model.train()
        total = 0.
        for ii in torch.randperm(n).split(T["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = fit_loss(ii)
            loss.backward()
            opt.step()
            total += len(ii) * float(loss.detach())
        model.eval()
        with torch.no_grad():
            val = float(dev_loss())
        check(np.isfinite(val+total), name)
        history.append(dict(name=name, epoch=e, fit=total/n, dev=val, lr=opt.param_groups[0]["lr"]))
        if val < best:
            best, epoch = val, e
            state = copy.deepcopy(model.state_dict())
        if e == 1 or e % 20 == 0:
            print(name, e, round(total/n, 6), round(val, 6), flush=True)
        sched.step()
    torch.save(state, OUT / (name+".pt"))
    model.load_state_dict(state)
    return history, dict(epoch=epoch, dev=best, initial=initial, parameters=sum(p.numel() for p in model.parameters()),
                         seconds=time.perf_counter()-start)


def scale_loss(logscale, observed):
    # For each x the expectation is minimized at exp(logscale)=E[observed|x].
    return (logscale + observed * (-logscale).exp()).mean()


def fit_scale(dev, oldnets, oldpar, par):
    torch.manual_seed(H["seed"])
    a, b = endpoints(dev)
    err, _ = original(oldnets, oldpar, a, b)
    scenes = np.random.default_rng(H["seed"]).permutation(np.unique(dev["scene"]))
    par["scale_fit_scenes"] = scenes[:H["train_scenes_in_dev"]]
    selected = np.isin(dev["scene"], par["scale_fit_scenes"])
    check(selected.any() and (~selected).any(), "dev split")
    par["level"] = err[selected].mean(0)
    x = torch.Tensor((a-par["a_mu"])/par["a_sd"])
    y = torch.Tensor(err/par["level"])
    net = ErrorScale()
    fit, val = [torch.as_tensor(np.where(m)[0]) for m in (selected, ~selected)]

    def loss(ii):
        return scale_loss(net(x[ii]), y[ii])

    history, rec = fit_model("scale", net, len(fit), lambda j:loss(fit[j]), lambda:loss(val))
    rec.update(fit_n=len(fit), holdout_n=len(val), holdout_scenes=len(scenes)-len(par["scale_fit_scenes"]))
    with torch.no_grad():
        outputs = net(x[val]).numpy()
    targets = y[val].numpy()
    rec["holdout_corr"] = [float(np.corrcoef(outputs[:, j], np.log(targets[:, j]))[0,1]) for j in (0,1)]
    return history, rec


def fit_transport(data, par):
    torch.manual_seed(T["seed"])
    ds = [(torch.Tensor(displacement(*endpoints(data[k]), par)),
           torch.tensor(data[k]["label"], dtype=torch.long)) for k in ("fit", "dev")]
    (train, label), (valid, truth) = ds
    net = Transport()
    noise = torch.randn(valid.size(), generator=torch.Generator().manual_seed(F["dev_noise_seed"]))

    def fit(ii):
        x = train[ii]
        t = torch.rand(len(ii), 1)
        z = t*x + (1-t)*torch.randn_like(x)
        cls = torch.where(torch.rand(len(ii)) < F["class_drop"], K, label[ii])
        return (net(z, t, cls)-x).square().mean()

    def loss():
        result = []
        for u in TS:
            t = torch.full((len(valid), 1), float(u))
            z = t*valid + (1-t)*noise
            for c in (truth, torch.full_like(truth, K)):
                result.append((net(z, t, c)-valid).square().mean())
        return torch.stack(result).mean()

    return fit_model("transport", net, len(train), fit, loss)


def gaussian(par, v, cls):
    # For z=t*x+(1-t)*epsilon the class-conditional posterior mean is affine.
    # Average the two opposite-noise predictions analytically.
    x = (v - par["mu"]) / par["sd"]
    centers = np.array([x[cls == k].mean(0) for k in range(K)])
    par["means"] = centers
    for key, d in [("within", x-centers[cls]), ("total", x)]:
        cov = d.T @ d / len(x)
        w, u = np.linalg.eigh(cov)
        check(w.min() > -1.e-10, "invalid covariance")
        par[key+"_basis"] = u
        par[key+"_attenuation"] = np.stack([(1-t)**2 / ((1-t)**2 + t**2*w) for t in TS])
        if key == "within":
            par["precision"] = 1./(w + F["control_ridge"])


def main():
    if (OUT/"fit.json").exists():
        print("verified", trained()[2]["chosen"])
        return
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    oldnets, oldpar, _ = previous()
    data, head, scenes = base.normal_sets()
    np.testing.assert_array_equal(oldpar["source_scenes"], scenes)
    a, b = endpoints(data["fit"])
    v = b-a
    par = dict(mu=v.mean(0), sd=v.std(0, ddof=1), a_mu=a.mean(0), a_sd=a.std(0, ddof=1),
               weight=head["weight"].astype(float), bias=head["bias"].astype(float),
               source_scenes=np.asarray(scenes))
    check(len(par["weight"]) == K and len(v[0]) == W and min(par["a_sd"]) > 0 and min(par["sd"]) > 0,
          "shape")
    gaussian(par, v, data["fit"]["label"])
    h1, scale = fit_scale(data["dev"], oldnets, oldpar, par)
    h2, flow = fit_transport(data, par)
    save("training.csv", h1+h2)
    np.savez_compressed(OUT / "params.npz", **par)
    shutil.copyfile(HERE/"protocol.yaml", OUT/"protocol.yaml")
    files = ["params.npz", "training.csv", "protocol.yaml", "transport.pt", "scale.pt"]
    write(OUT / "fit.json", dict(code=signature(), prior=digest(base.OUT/"lock.json"),
          files={k:digest(OUT/k) for k in files}, chosen=dict(scale=scale, transport=flow),
          base=P["base"], data=base.archive.P["manifest_sha"], weight=base.archive.P["weight_sha"],
          inventory=base.archive.P["inventory_sha"], python=sys.version, torch=str(torch.__version__),
          numpy=np.__version__, counts={k:len(d["label"]) for k,d in data.items()}))
    print("done", trained()[2]["chosen"])


if __name__ == "__main__":
    main()
