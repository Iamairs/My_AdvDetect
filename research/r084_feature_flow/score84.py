"""Measure discrepancies at known positions on the paired feature segment, with fixed controls."""
from common84 import (np, torch, P, C, W, TIMES, endpoints, interpolation, norm_state, check)

SCORES = [
    "flow", "cosine", "start", "quarter", "middle", "three_quarters", "end",
    "endpoint_avg", "internal", "start_cosine", "middle_cosine", "end_cosine",
    "endpoint_cosine", "internal_cosine", "no_time", "no_time_cosine",
    "length_error", "angular_part", "displacement", "mean_error", "spread",
    "regression", "regression_cosine", "ridge_flow", "ridge", "ridge_output",
    "md_early", "md_deep", "md_signed", "margin",
]


def components(prediction, target):
    """The squared error equals squared length difference plus the angular term."""
    p = np.sqrt(np.mean(prediction**2, -1))
    q = np.sqrt(np.mean(target**2, -1))
    product = p * q
    check(product.min() > C["numerical_floor"], "degenerate velocity")
    cosine = 1 - np.clip(np.mean(prediction * target, -1) / product, -1., 1.)
    mse = np.mean((prediction - target)**2, -1)
    length = (p - q)**2
    angular = 2 * product * cosine
    np.testing.assert_allclose(mse, length + angular, atol=2e-13, rtol=1e-10)
    return mse, cosine, length, angular


def read_path(net, states, time):
    return net(torch.from_numpy(states), torch.from_numpy(time)).numpy()


def path_scores(nets, par, a, b):
    actual = (b - a)[:, None, :]
    ts = np.broadcast_to(TIMES[None, :, None], (len(a), len(TIMES), 1)).copy()
    obs = interpolation(a[:, None, :], actual, ts)
    state = norm_state(obs, par)
    pred = read_path(nets["flow"], state, ts)
    mse, cos, mag, ang = components(pred, actual)
    midpoint = np.full_like(ts, .5)
    static = read_path(nets["flow"], state, midpoint)
    cmse, ccos, _, _ = components(static, actual)
    reg = read_path(nets["regression"], state[:, :1], ts[:, :1])
    rmse, rcos, _, _ = components(reg, actual)
    vbar = pred.mean(1, keepdims=True)
    mean_error = np.mean((actual - vbar)**2, (1, 2))
    spread = np.mean((pred - vbar)**2, (1, 2))
    np.testing.assert_allclose(mean_error + spread, mse.mean(1), rtol=1e-10, atol=1e-13)
    check(len(TIMES) == 5 and TIMES[0] == 0 and TIMES[2] == .5 and TIMES[-1] == 1, "grid")
    vals = dict(flow=mse.mean(1), cosine=cos.mean(1), start=mse[:, 0], quarter=mse[:, 1],
                middle=mse[:, 2], three_quarters=mse[:, 3], end=mse[:, 4],
                endpoint_avg=mse[:, [0, -1]].mean(1), internal=mse[:, 1:-1].mean(1),
                start_cosine=cos[:, 0], middle_cosine=cos[:, 2], end_cosine=cos[:, 4],
                endpoint_cosine=cos[:, [0, -1]].mean(1), internal_cosine=cos[:, 1:-1].mean(1),
                no_time=cmse.mean(1), no_time_cosine=ccos.mean(1), length_error=mag.mean(1),
                angular_part=ang.mean(1), displacement=(actual**2).mean((1, 2)), mean_error=mean_error,
                spread=spread, regression=rmse[:, 0], regression_cosine=rcos[:, 0])
    lin = []
    for j in range(len(TIMES)):
        x = (obs[:, j] - par[f"m{j}"]) / par[f"s{j}"]
        lin.append(np.mean((x @ par[f"r{j}"] + par["v_mean"] - actual[:, 0])**2, 1))
        if j == 0:
            vals["ridge_output"] = np.mean((x @ par["direct"] + par["b_mean"] - b)**2, 1)
    vals["ridge_flow"], vals["ridge"] = np.mean(lin, 0), lin[0]
    aux = dict(mse=mse, cos=cos, mag=mag, ang=ang, static=cmse, linear=np.stack(lin, 1))
    return vals, aux


@torch.no_grad()
def score(nets, par, pack, batch=None):
    a, b = endpoints(pack)
    n = batch or C["batch"]
    results = [path_scores(nets, par, a[j:j+n], b[j:j+n]) for j in range(0, len(a), n)]
    vals, aux = [{k: np.concatenate([r[i][k] for r in results]) for k in results[0][i]} for i in (0, 1)]
    logits = b @ par["weight"].T + par["bias"]
    order = np.sort(logits, axis=1)
    vals["margin"] = order[:, -2] - order[:, -1]
    for key in ("early", "deep", "signed"):
        x = (pack[key].astype(float) - par[key+"_mu"]) / par[key+"_sd"]
        residual = x - par[key+"_means"][logits.argmax(1)]
        vals["md_"+key] = ((residual @ par[key+"_inv"]) * residual).sum(1)
    check(set(vals) == set(SCORES) and SCORES[:2] == [P["primary"], P["direction"]], "methods")
    aux["values"] = np.column_stack([vals[k] for k in SCORES])
    check(all(np.isfinite(v).all() for v in aux.values()), "non-finite")
    return aux
