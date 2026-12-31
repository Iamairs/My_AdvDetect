"""Two copies start at the same observed h. Only the admissible displacements differ."""

from common83 import (C, P, RANDOM, BRANCHES, check, torch, np, standardized)

SCORES = ["gap", "first", "last", "relative", "projected_gradient", "initial", "ridge",
          "pca", "random_mean", *RANDOM, "margin", "md_signed"]
DIAGNOSTICS = ("errors", "moves", "free_drop", "free_flip", "first_energy", "signed_direction")


def project(v, lower, q):
    """Euclidean projection onto d >= lower and d @ q == 0, one sample at a time.

    In the Lagrange dual d = max(lower, v - lambda @ q.T). The active-set
    solve is tiny (nine multipliers), without discarding the zero ReLU units.
    """
    lam = v @ q
    for iteration in range(1, C["projection_passes"] + 1):
        proposal = v - lam @ q.T
        out = torch.maximum(proposal, lower)
        residual = out @ q
        if residual.abs().max().item() < C["projection_tolerance"]:
            return out, iteration
        active = (proposal > lower).unsqueeze(-1)
        jac = q.T @ (active * q)
        lam = lam + torch.linalg.solve(jac, residual.unsqueeze(-1)).squeeze(-1)
    raise ArithmeticError(f"Unresolved equality: {residual.abs().max().item()}")


def error_grad(net, x, target):
    u = x.detach().requires_grad_(True)
    r = net(u) - target
    grad = torch.autograd.grad(0.5 * r.square().sum(), u)[0]
    return r.detach().square().mean(-1), grad


def tensors(par):
    return {k: torch.as_tensor(par[k]) for k in
            [*BRANCHES[1:], "B", "deep_mean", "deep_sd", "weight", "bias", "step"]}


def trajectories(net, t, h, observed):
    """Use one fixed step and identical feature coordinates for every branch."""
    h0 = torch.as_tensor(h, dtype=torch.float64)
    x0 = (h0 - t["deep_mean"]) / t["deep_sd"]
    lower = -h0 / t["deep_sd"]
    target = torch.as_tensor(observed, dtype=torch.float64)
    logits = h0 @ t["weight"].T + t["bias"]
    top = logits.argmax(1)
    B = t["B"]
    n, branches = len(h0), len(BRANCHES)
    steps = C["steps"]
    base, g0 = error_grad(net, x0, target)
    errors = torch.empty((n, branches, steps + 1), dtype=x0.dtype)
    errors[:, :, 0] = base[:, None]
    moves = torch.empty((n, branches, steps), dtype=x0.dtype)
    free_drop = torch.empty((n, steps), dtype=x0.dtype)
    free_flip = torch.empty((n, steps), dtype=torch.bool)
    d = torch.zeros((branches, *x0.shape), dtype=x0.dtype)
    g = g0.expand_as(d)
    worst, bound, passes = 0., 0., 0
    for step in range(steps):
        proposed = d - t["step"] * g
        d[0] = torch.maximum(proposed[0], lower)
        for j, branch in enumerate(BRANCHES[1:], 1):
            d[j], it = project(proposed[j], lower, t[branch])
            passes = max(passes, it)
            worst = max(worst, float((d[j] @ t[branch]).abs().max()))
        drift = d[1] @ B
        worst = max(worst, float((drift.amax(1) - drift.amin(1)).max()))
        bound = min(bound, float(((d - lower) * t["deep_sd"]).min()))
        new_logits = logits + d[0] @ B
        free_drop[:, step] = -(d[0] @ B).gather(1, top[:, None]).squeeze(1)
        free_flip[:, step] = new_logits.argmax(1) != top
        moves[:, :, step] = d.norm(dim=-1).T
        if step + 1 == steps:
            err = (net(d + x0) - target).square().mean(-1)
        else:
            err, g = error_grad(net, d + x0, target)
        errors[:, :, step + 1] = err.T
    check(worst < C["centered_logit_tolerance"] and bound >= -1e-12, "invalid projection")
    result = dict(errors=errors.numpy(), moves=moves.numpy(), free_flip=free_flip.numpy(),
                  free_drop=free_drop.numpy(), first_energy=(g0 @ t["decision"]).square().sum(1).numpy(),
                  signed_direction=(g0 @ B).gather(1, top[:, None]).squeeze(1).numpy())
    return result, dict(max_residual=worst, min_feature=bound, max_passes=passes)


def measurements(diag, rows, par):
    x, y = standardized(rows, par)
    e = diag["errors"]
    gap = e[:, 1, 1:] - e[:, 0, 1:]
    drop = (e[:, 0, 0:1] - e[:, 0, 1:]).mean(1)
    gap_mean = gap.mean(1)
    base = e[:, 0, 0]
    scores = dict(gap=gap_mean, first=gap[:, 0], last=gap[:, -1],
                  relative=gap_mean / np.maximum(drop, C["min_denominator"]),
                  projected_gradient=diag["first_energy"], initial=base,
                  ridge=np.square(x @ par["ridge"] - y).mean(1))
    for i, name in enumerate(BRANCHES[2:], 2):
        scores[name] = (e[:, i, 1:] - e[:, 0, 1:]).mean(1)
    scores["random_mean"] = np.mean([scores[k] for k in RANDOM], axis=0)
    logits = rows["deep"].astype(float) @ par["weight"].T + par["bias"]
    ranks = np.sort(logits, axis=1)
    scores["margin"] = ranks[:, -2] - ranks[:, -1]
    u = (rows["signed"].astype(float) - par["md_mu"]) / par["md_sd"]
    res = u - par["md_means"][logits.argmax(1)]
    scores["md_signed"] = ((res @ par["md_inv"]) * res).sum(1)
    check(P["primary"] == SCORES[0] and set(scores) == set(SCORES), "method names")
    return np.column_stack([scores[k] for k in SCORES])


def score(net, par, rows, *, batch=None):
    t = tensors(par)
    _, y = standardized(rows, par)
    batches = []
    b = batch or C["batch"]
    for start in range(0, len(y), b):
        part = slice(start, start+b)
        batches.append(trajectories(net, t, rows["deep"][part], y[part]))
    diag = {k: np.concatenate([a[k] for a, _ in batches]) for k in DIAGNOSTICS}
    meta = {k: f(m[k] for _, m in batches)
            for k, f in [("max_residual", max), ("min_feature", min), ("max_passes", max)]}
    vals = measurements(diag, rows, par)
    errs = diag["errors"]
    check(np.isfinite(vals).all() and np.isfinite(errs).all(), "invalid scores")
    meta.update(increases=int((np.diff(errs, axis=2) > 1e-12).sum()),
                negative_gaps=int((vals[:, 0] < 0).sum()), n=len(vals))
    diag["values"] = vals
    return diag, meta
