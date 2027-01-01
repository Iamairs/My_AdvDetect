"""Predict the same unobserved endpoint after each newly observed channel summary."""
from copy import deepcopy
from observe96 import (P, T, I, N, OUT, HERE, np, torch, observations, check, digest, save, write)
from torch import nn
from threadpoolctl import threadpool_limits


def standardized(packs):
    fit = packs["fit"]
    result, par = {}, {}
    for key in ("observed", "y"):
        v = fit[key].astype(float)
        par[key+"_mu"] = v.mean(0)
        par[key+"_sd"] = v.std(0).clip(min=I["floor"])
    for group, pack in packs.items():
        x, y = [(pack[k].astype(float)-par[k+"_mu"])/par[k+"_sd"] for k in ("observed", "y")]
        check(np.isfinite(x).all() and np.isfinite(y).all(), "feature values")
        result[group] = (torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32))
    return result, par


class Endpoint(nn.Module):
    def __init__(self):
        super().__init__()
        d = T["hidden"]
        self.context = nn.ModuleList(nn.Linear(ch, d) for ch in I["channels"])
        self.cell = nn.GRUCell(d, d)
        self.head = nn.Linear(d, I["target"]+1)

    def forward(self, x, history):
        h, out = None, []
        for a, v in zip(self.context, x.split(I["channels"], dim=1), strict=True):
            h = self.cell(a(v), h if history else None)
            out.append(self.head(h))
        z = torch.stack(out, dim=1)
        return z[:, :, :-1], z[:, :, -1].clamp(*T["log_variance"])


def metric(y, pred, logvar):
    mse = (y[:, None, :] - pred).square().mean(-1)
    scaled = mse * torch.exp(-logvar)
    return dict(mse=mse, variance=logvar.exp(), scaled=scaled, nll=.5*(scaled+logvar))


def fit(data, history):
    torch.manual_seed(T["seed"])
    net = Endpoint()
    optimizer = torch.optim.Adam(net.parameters(), lr=T["lr"])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T["epochs"], T["final_lr"])
    x, y = data["fit"]
    xv, yv = data["dev"]
    losses, best = [], np.inf
    for epoch in range(1, T["epochs"]+1):
        total = 0.
        net.train()
        for i in torch.randperm(len(x)).split(T["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = metric(y[i], *net(x[i], history))["nll"].mean()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(i)
        decay.step()
        net.eval()
        with torch.no_grad():
            val = metric(yv, *net(xv, history))
            obj = val["nll"].mean().item()
            mse = val["mse"][:, -1].mean().item()
        losses.append(dict(epoch=epoch, train=total/len(x), dev=obj, last_mse=mse))
        if obj < best:
            best, chosen, state = obj, epoch, deepcopy(net.state_dict())
    net.load_state_dict(state)
    key = "recurrent" if history else "memoryless"
    save(OUT/(key+".csv"), losses)
    torch.save(state, OUT/(key+".pt"))
    print(key, "chosen", chosen, "dev NLL", round(best, 5))
    return net.eval().requires_grad_(False), chosen


def ridge(data, history):
    """Use a separate validation-selected ridge estimator at every visible depth."""
    x, target = [q.numpy().astype(float) for q in data["fit"]]
    limits = np.cumsum([0, *I["channels"]])
    pred = {k: [] for k in data if k != "fit"}
    selections = []
    for l, r in zip(limits, limits[1:]):
        view = slice(0 if history else l, r)
        z = x[:, view]
        vals, vec = np.linalg.eigh(z.T @ z)
        projected = (vec.T @ z.T) @ target
        candidates = []
        v, y = data["dev"]
        left = v.numpy()[:, view] @ vec
        for lam in T["ridge"]:
            error = left @ (projected / (vals[:, None]+lam)) - y.numpy()
            candidates.append(np.square(error).mean())
        lam = T["ridge"][int(np.argmin(candidates))]
        weights = vec @ (projected / (vals[:, None]+lam))
        for k in pred:
            a, b = data[k]
            pred[k].append(np.square(a.numpy()[:, view] @ weights-b.numpy()).mean(1))
        selections.append(lam)
    return {k: np.stack(v, 1) for k, v in pred.items()}, selections


def shuffled(x, labels):
    rng = np.random.default_rng(I["shuffle_seed"])
    order = np.arange(len(x))
    for value in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == value))
        check(len(members) > 1, "singleton")
        order[members] = np.roll(members, 1)
    check(np.all(order != np.arange(len(order))) and np.all(labels[order] == labels), "derangement")
    y = x.clone()
    y[:, :-I["channels"][-1]] = x[order, :-I["channels"][-1]]
    return y


def verify(net, x):
    # Neither a later layer nor the true endpoint can affect an earlier forecast.
    a = x[:6]
    baseline = net(a, True)[0]
    individual = torch.cat([net(r, True)[0] for r in a.split(1)])
    torch.testing.assert_close(baseline, individual, rtol=1.e-4, atol=1.e-5)
    for k, start in enumerate(np.cumsum(I["channels"])[:-1], 1):
        y = a.clone()
        y[:, start:] = 17.
        for v, w in zip(net(a, True), net(y, True)):
            torch.testing.assert_close(v[:, :k], w[:, :k], atol=0, rtol=0)
    return float((baseline-individual).abs().max())

def compare(errors, scenes):
    spec = P["check"]["bootstrap"]
    ids, ix = np.unique(scenes, return_inverse=True)
    boots = np.random.default_rng(spec["seed"]).multinomial(
        len(ids), np.full(len(ids), 1./len(ids)), size=spec["repeats"])[:, ix]
    n = boots.sum(1)
    rows = []
    for method in P["check"]["compare"] + ["wrong_history"]:
        delta = errors["recurrent"]["dev"]-errors[method]["dev"]
        for j in range(N):
            b = (boots @ delta[:, j])/n
            lo, hi = np.quantile(b, [.025, .975])
            rows.append(dict(versus=method, step=j+1, delta=delta[:, j].mean(), low=lo, high=hi))
    save(OUT/"differences.csv", rows)
    return {r["versus"]: r["high"] < 0 for r in rows if r["step"] == N and r["versus"] in P["check"]["compare"]}


def main():
    check(not (OUT/"review.json").exists(), "completed")
    torch.use_deterministic_algorithms(True)
    groups = observations()
    data, par = standardized(groups)
    np.savez_compressed(OUT/"standardization.npz", **par)
    errors, extra, best, files = {}, {}, {}, ["observations.json", "standardization.npz"]
    for key, history in (("recurrent", True), ("memoryless", False)):
        model, best[key] = fit(data, history)
        errors[key] = {}
        files += [key+".csv", key+".pt"]
        for group, (x, y) in data.items():
            if group == "fit":
                continue
            stats = metric(y, *model(x, history))
            errors[key][group] = stats["mse"].numpy().astype(float)
            extra[key, group] = {f: v.numpy() for f, v in stats.items() if f != "mse"}
        if history:
            parameters = sum(p.numel() for p in model.parameters())
            x, y = data["dev"]
            batch_error = verify(model, x)
            swap = shuffled(x, groups["dev"]["label"])
            err = metric(y, *model(swap, True))
            errors["wrong_history"] = {"dev": err["mse"].numpy().astype(float)}
            extra["wrong_history", "dev"] = {f: a.numpy() for f, a in err.items() if f != "mse"}
    for key, history in (("ridge_current", False), ("ridge_all", True)):
        errors[key], best[key] = ridge(data, history)
    rows, arrays = [], {}
    for key, cases in errors.items():
        for group, e in cases.items():
            arrays[key+"_"+group] = e
            print(key, group, np.round(e.mean(0), 5))
            for i in range(N):
                info = extra.get((key, group), {})
                row = dict(method=key, group=group, n=len(e), step=i+1,
                           mse=e[:, i].mean(), median=np.median(e[:, i]))
                for field in ("variance", "nll", "scaled"):
                    row[field] = info[field][:, i].mean() if info else None
                row["scaled_p95"] = np.quantile(info["scaled"][:, i], .95) if info else None
                rows.append(row)
    save(OUT/"forecast.csv", rows)
    np.savez_compressed(OUT/"errors.npz", **arrays)
    results = compare(errors, groups["dev"]["scene"])
    files += ["forecast.csv", "differences.csv", "errors.npz"]
    check(len(results) == 3, "control count")
    write(OUT/"review.json", dict(code=digest(HERE/"learn96.py"), chosen=best, parameters=parameters,
          checks={k: bool(v) for k, v in results.items()}, pass_all=all(results.values()),
          batch_max_abs=batch_error, files={k: digest(OUT/k) for k in files}))
    print("Normal-only evidence", results)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
