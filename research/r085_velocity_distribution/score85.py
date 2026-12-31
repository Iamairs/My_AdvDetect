"""Two independent scores. Feature paths are observations, not integrated image trajectories."""
from common85 import (np, torch, check, TS, F, W, K, original, pairs, displacement, base, endpoints)

SCORES = [
    "scaled_mse", "scaled_cosine", "flow", "cosine", "channel_mse", "expected_mse", "expected_cosine",
    "regression", "md_signed", "transport", "marginal", "relative", "gaussian", "gaussian_total",
    "gaussian_relative", "md_displacement", "center_energy", "unweighted", "middle", "zero_noise",
    "single", "independent",
]
NORM_KEYS = ("original", "transport", "marginal", "gaussian", "gaussian_total")


def gaussian_residual(par, x, label=None):
    key = "total" if label is None else "within"
    delta = x if label is None else x-par["means"][label]
    basis = par[key+"_basis"]
    factor = par[key+"_attenuation"]
    return (((delta @ basis)[:, None] * factor[None]) @ basis.T)


def fields(net, x, label, noise):
    """Input x is a standardized *movement*, not an image. Never pass x separately to net."""
    t = torch.tensor(TS).view(1, -1, 1)
    loc = torch.from_numpy(x)[:, None]
    cls = torch.from_numpy(label).long()[:, None]

    def predict(eps, c):
        z = t * loc + (1-t) * torch.as_tensor(eps)
        return net(z, t, c).numpy()

    null = torch.full_like(cls, K)
    plus, minus = predict(noise, cls), predict(-noise, cls)
    condition = (plus + minus)/2
    marginal = (predict(noise, null) + predict(-noise, null))/2
    return condition, marginal, plus, predict(np.zeros_like(noise), cls)


@torch.no_grad()
def errors(nets, par, prior, a, b, noise=None):
    oldnets, oldpar = prior
    pred = (b @ par["weight"].T + par["bias"]).argmax(1)
    losses, original_resid = original(oldnets, oldpar, a, b)
    inp = torch.from_numpy((a-par["a_mu"])/par["a_sd"])
    expected = nets["scale"](inp).exp().numpy() * par["level"]
    x = displacement(a, b, par)
    eps = pairs(F["score_noise_seed"]) if noise is None else noise
    point, marginal, single, zero = fields(nets["transport"], x, pred, eps)
    alt = []
    t = torch.tensor(TS)[None,:,None]
    z = torch.tensor(x)[:,None]*t
    cls = torch.from_numpy(pred).long()[:,None]
    for seed in F["probe_seeds"]:
        e = pairs(seed)
        noise_t = torch.tensor(e)[None,None]*(1-t)
        alt.append([nets["transport"](z+d, t, cls).numpy() for d in (noise_t, -noise_t)])
    # A distinct second draw per pair. Reusing the other primary draws would
    # artificially reduce the estimated variance of the independent comparator.
    others = []
    for seed in (F["score_noise_seed"], *F["probe_seeds"]):
        e = pairs(np.random.SeedSequence(seed, spawn_key=(1,)))
        others.append(nets["transport"](z + (1-t)*torch.tensor(e), t, cls).numpy())
    delta = x-par["means"][pred]
    residual = dict(original=original_resid, transport=point-x[:, None],
                    marginal=marginal-x[:, None], gaussian=gaussian_residual(par, x, pred),
                    gaussian_total=gaussian_residual(par, x))
    aux = dict(actual=losses, expected=expected, pred=pred, md=((delta@par["within_basis"])**2
               * par["precision"]).sum(1), center=(delta**2).mean(1),
               zero=zero-x[:, None], single=single-x[:, None],
               independent=(single+others[0])/2 - x[:, None])
    for j, (plus, minus) in enumerate(alt):
        aux["anti"+str(j)] = (plus + minus)/2 - x[:, None]
        aux["one"+str(j)] = plus - x[:, None]
        aux["ind"+str(j)] = (plus + others[j+1])/2 - x[:, None]
    return residual, aux


def scales(nets, par, prior, dev):
    residual, _ = errors(nets, par, prior, *endpoints(dev))
    std = {key:residual[key].var(0, ddof=1) for key in NORM_KEYS}
    check(all(v.min() > 0 and np.isfinite(v).all() for v in std.values()), "dev variance")
    return std


def block(nets, par, prior, std, a, b, signed):
    residual, aux = errors(nets, par, prior, a, b)
    actual, expected = aux["actual"], aux["expected"]
    vals = dict(scaled_mse=actual[:,0]/expected[:,0], scaled_cosine=actual[:,1]/expected[:,1],
                flow=actual[:,0], cosine=actual[:,1], expected_mse=expected[:,0], expected_cosine=expected[:,1],
                md_displacement=aux["md"], center_energy=aux["center"])
    oldnets, oldpar = prior
    obs = torch.from_numpy(base.norm_state(a, oldpar))
    reg = oldnets["regression"](obs, torch.zeros_like(obs[:, :1])).numpy()
    vals["regression"] = ((reg-(b-a))**2).mean(1)
    diff = (signed-oldpar["signed_mu"])/oldpar["signed_sd"] - oldpar["signed_means"][aux["pred"]]
    vals["md_signed"] = ((diff@oldpar["signed_inv"])*diff).sum(1)

    paths = {k: (r**2/std[k]).mean(2) for k,r in residual.items()}
    for k, y in paths.items():
        vals["channel_mse" if k=="original" else k] = y.mean(1)
    vals.update(relative=vals["transport"]/vals["marginal"],
                gaussian_relative=vals["gaussian"]/vals["gaussian_total"],
                unweighted=(residual["transport"]**2).mean((1,2)),
                middle=paths["transport"][:, len(TS)//2])

    def readout(k):
        return (aux[k]**2/std["transport"]).mean((1,2))

    vals.update(zero_noise=readout("zero"), single=readout("single"), independent=readout("independent"))
    check(set(vals) == set(SCORES), "method mismatch")
    diag = dict(values=np.column_stack([vals[k] for k in SCORES]), pred_check=aux["pred"], **paths)
    for key, col in (("anti","transport"), ("one","single"), ("ind","independent")):
        diag[key] = np.column_stack([vals[col], *[readout(key+str(i)) for i in range(len(F["probe_seeds"]))]])
    return diag


@torch.no_grad()
def score(nets, par, prior, std, pack, batch=None):
    a, b = endpoints(pack)
    signed = pack["signed"].astype(float)
    n = batch or F["batch"]
    blocks = [block(nets, par, prior, std, a[i:i+n], b[i:i+n], signed[i:i+n])
              for i in range(0,len(a),n)]
    data = {k:np.concatenate([p[k] for p in blocks]) for k in blocks[0]}
    check(all(np.isfinite(x).all() for x in data.values()), "invalid score")
    return data
