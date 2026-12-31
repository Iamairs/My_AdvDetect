"""Fit the fixed one-hidden-layer predictor, normalizers and baselines on normal features."""
import copy
import shutil
import sys

from common83 import (P, C, TRAIN, HERE, OUT, SOURCE, RANDOM, torch, np, decoder, check, save,
                      trained, archive, signature, digest, write, normal_sets, standardized,
                      centered_weights, projector_basis)


def train(train_data, validation):
    torch.manual_seed(TRAIN["seed"])
    torch.use_deterministic_algorithms(True)
    net = decoder()
    x, y = (torch.from_numpy(a).float() for a in train_data)
    dev_x, dev_y = (torch.from_numpy(a).float() for a in validation)
    opt = torch.optim.AdamW(net.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN["epochs"], TRAIN["min_lr"])
    best, history = np.inf, []
    for epoch in range(1, TRAIN["epochs"] + 1):
        for idx in torch.randperm(len(x)).split(TRAIN["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = (net(x[idx]) - y[idx]).square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            fit = float((net(x) - y).square().mean())
            dev = float((net(dev_x) - dev_y).square().mean())
        history.append(dict(epoch=epoch, train_mse=fit, dev_mse=dev, lr=opt.param_groups[0]["lr"]))
        if dev < best:
            best, chosen, state = dev, epoch, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(epoch, "fit/dev", round(fit, 5), round(dev, 5), flush=True)
        sched.step()
    save("training.csv", history)
    net.load_state_dict(state)
    torch.save(state, OUT / "decoder.pt")
    return net.eval().requires_grad_(False).double(), history[chosen - 1]


def choose_step(net, dev):
    # For half squared L2 loss, J^T J is the local Gauss-Newton matrix.
    # Use its largest eigenvalue over the normal dev set, never the test sets.
    from scipy.linalg import svdvals
    w1, b1, w2, _ = [t.numpy() for t in net.parameters()]
    a = dev @ w1.T + b1
    s = 1 / (1 + np.exp(-a))
    deriv = s * (1 + a * (1 - s))
    spectral = np.array([svdvals((w2 * g) @ w1, check_finite=False)[0] for g in deriv])
    return C["step_scale"] / spectral.max()**2, spectral


def main():
    if (OUT / "fit.json").exists():
        print("Verified fit", trained()[2]["chosen"])
        return
    OUT.mkdir(exist_ok=True, parents=True)
    sets, head, scenes = normal_sets()
    a = sets["fit"]
    par = dict(weight=head["weight"].astype(float), bias=head["bias"].astype(float),
               source_scenes=np.asarray(scenes))
    for key in ("deep", "c3"):
        par[key + "_mean"] = a[key].astype(float).mean(0)
        par[key + "_sd"] = a[key].astype(float).std(0, ddof=1)
        check(par[key + "_sd"].min() > 0, key)
    x, y = standardized(a, par)
    dx, dy = standardized(sets["dev"], par)
    par["ridge"] = np.linalg.solve(x.T @ x + TRAIN["ridge"] * np.eye(x.shape[1]), x.T @ y)
    par["B"] = centered_weights(par["weight"], par["deep_sd"])
    par["decision"] = projector_basis(par["B"])
    rank = par["decision"].shape[1]
    par["pca"] = np.linalg.eigh(x.T @ x)[1][:, -rank:]
    for name, seed in zip(RANDOM, C["random_seeds"]):
        par[name] = np.linalg.qr(np.random.default_rng(seed).standard_normal((x.shape[1], rank)))[0]
    for name, array in zip(("mu", "sd", "means", "inv"), archive.md_fit(a["signed"], a["label"])):
        par["md_" + name] = array
    net, chosen = train((x, y), (dx, dy))
    step, spectral = choose_step(net, dx)
    par["step"] = step
    np.savez_compressed(OUT / "params.npz", **par)
    shutil.copyfile(HERE / "protocol.yaml", OUT / "protocol.yaml")
    baseline = {"constant": float(np.mean(dy**2)), "ridge": float(np.mean((dx @ par["ridge"] - dy)**2))}
    checks = {name: float(np.square(par["decision"].T @ par[name]).sum() / rank)
              for name in ["pca", *RANDOM]}
    sizes = {key: dict(n=len(sets[key]["scene"]), scenes=len(set(sets[key]["scene"]))) for key in SOURCE}
    files = ["training.csv", "protocol.yaml", "decoder.pt", "params.npz"]
    write(OUT / "fit.json", dict(code=signature(), files={k: digest(OUT / k) for k in files},
          chosen=chosen, step=step, dev_spectral=np.quantile(spectral, [0, .5, 1]).tolist(),
          groups=sizes, baseline_mse=baseline, rank=rank, overlap=checks, base=P["base"],
          data=archive.P["manifest_sha"], weight=archive.P["weight_sha"], archive=archive.P["inventory_sha"],
          seed=TRAIN["seed"], parameters=sum(p.numel() for p in net.parameters()),
          python=sys.version, torch=str(torch.__version__), numpy=np.__version__))
    print("selected", trained()[2]["chosen"], "step", step, "baselines", baseline, "overlap", checks)


if __name__ == "__main__":
    main()
