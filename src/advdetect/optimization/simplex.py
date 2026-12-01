"""Simplex QP with convergence diagnostics and envelope input gradients."""
from __future__ import annotations

import math
import torch
import numpy as np


def simplex_projection(values):
    ordered = values.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, values.shape[-1] + 1, device=values.device, dtype=values.dtype)
    cumulative = ordered.cumsum(-1) - 1
    active = (ordered - cumulative / ranks > 0).sum(-1, keepdim=True).clamp_min(1)
    offset = cumulative.gather(-1, active - 1) / active
    return (values - offset).clamp_min(0)


def simplex_value(gram, linear, constant, steps, tolerance=1e-5, lipschitz=None):
    # Only the convex optimizer is run without autograd. The returned objective
    # is rebuilt from the original differentiable coefficients (Danskin).
    with torch.no_grad():
        a, b = gram.detach(), linear.detach()
        lip = (2 * torch.linalg.eigvalsh(a).amax(-1).clamp_min(1e-12)
               if lipschitz is None else lipschitz)
        w = torch.full_like(b, 1 / b.shape[-1])
        extrapolated, momentum = w, 1.
        for iteration in range(int(steps)):
            gradient = 2 * (torch.bmm(a, extrapolated[..., None]).squeeze(-1) - b)
            updated = simplex_projection(extrapolated - gradient / lip[:, None])
            next_momentum = (1 + math.sqrt(1 + 4 * momentum ** 2)) / 2
            extrapolated = updated + (momentum - 1) / next_momentum * (updated - w)
            w, momentum = updated, next_momentum
            if (iteration + 1) % 50 == 0 or iteration + 1 == int(steps):
                grad = 2 * (torch.bmm(a, w[..., None]).squeeze(-1) - b)
                gap = ((grad * w).sum(-1) - grad.amin(-1)).clamp_min(0)
                if float(gap.max()) <= tolerance:
                    break
    value = (w * (torch.bmm(gram, w[..., None]).squeeze(-1) - 2 * linear)).sum(-1) + constant
    return value, w, gap, iteration + 1


class FixedSimplexQP:
    """Reusable CPU OSQP factorizations for fixed class reference matrices.

    Optimization produces detached minimizers; value() rebuilds the exact
    differentiable objective. No BPDA or straight-through QP approximation.
    """
    def __init__(self, class_grams):
        import osqp
        from scipy import sparse
        self.solvers = []
        self.grams = class_grams.detach().double().cpu().numpy()
        for matrix in self.grams:
            k = len(matrix)
            solver = osqp.OSQP()
            solver.setup(P=sparse.csc_matrix(matrix + matrix.T), q=np.zeros(k),
                         A=sparse.vstack([sparse.eye(k), np.ones((1,k))], format='csc'),
                         l=np.r_[np.zeros(k),1.], u=np.r_[np.full(k,np.inf),1.],
                         verbose=False, eps_abs=1e-8, eps_rel=1e-8, max_iter=10000,
                         polishing=True, warm_starting=True)
            self.solvers.append(solver)

    def value(self, gram, linear, constant, classes):
        detached = linear.detach().double().cpu().numpy()
        identities = classes.detach().cpu().tolist()
        solutions, iterations = [], []
        for row, c in zip(detached, identities):
            solver = self.solvers[c]
            solver.update(q=-2*row)
            result = solver.solve(raise_error=True)
            if result.x is None or not np.isfinite(result.x).all():
                raise FloatingPointError('OSQP returned nonfinite minimizer')
            feasible = np.maximum(result.x,0)
            feasible /= feasible.sum()
            solutions.append(feasible)
            iterations.append(int(result.info.iter))
        w = torch.as_tensor(np.stack(solutions),device=linear.device,dtype=linear.dtype)
        gradient = torch.bmm(gram + gram.transpose(1,2),w[...,None]).squeeze(-1) - 2*linear
        gap = ((gradient*w).sum(-1)-gradient.amin(-1)).clamp_min(0)
        value = (w*(torch.bmm(gram,w[...,None]).squeeze(-1)-2*linear)).sum(-1)+constant
        return value,w,gap,max(iterations)
