"""Certify max-ensemble decisions without always solving both reference fits."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch


@dataclass
class Bank:
    """Prepared quadratic objectives for ordered, class-specific reference identities."""

    references: torch.Tensor
    gram: torch.Tensor
    solver: object
    gap_limit: float

    @classmethod
    def fit(cls, references, eta, gap_limit, solver_type):
        ref = torch.as_tensor(references, dtype=torch.float64)
        gram = (ref @ ref.transpose(1, 2)) / ref.shape[-1] + eta * torch.eye(ref.shape[1], dtype=ref.dtype)
        return cls(ref, gram, solver_type(gram), gap_limit)

    def coefficients(self, query, labels):
        x = torch.as_tensor(query, dtype=self.references.dtype)
        width = self.references.shape[-1]
        return self.gram[labels], (self.references[labels] @ x.unsqueeze(-1)).squeeze(-1) / width, x.square().mean(1)

    def min_score(self, gram, linear, constant, labels):
        value, weight, gap, _ = self.solver.value(gram, linear, constant, labels)
        if not bool((gap <= self.gap_limit).all()):
            raise ValueError('A branch solution did not satisfy the stored optimality tolerance')
        return value, weight


def feasible_bound(gram, linear, constant, weight):
    """Upper-bound the optimum using a feasible weight and one feasible line search."""
    gw = (gram @ weight.unsqueeze(-1)).squeeze(-1)
    grad = gw - linear
    entering = grad.argmin(-1, keepdim=True)
    point = torch.zeros_like(weight).scatter_(1, entering, 1.)
    direction = point - weight
    derivative = 2 * (grad * direction).sum(-1)
    curvature = (direction * (gram @ direction.unsqueeze(-1)).squeeze(-1)).sum(-1)
    step = (-derivative / (2 * curvature.clamp_min(1e-16))).clamp(0., 1.)
    current = (weight * (gw - 2 * linear)).sum(-1) + constant
    improved = current + step * (derivative + step * curvature)
    return current, torch.minimum(current, improved)


def evaluate(first, second, query_first, query_second, labels, cuts, *, screen=True, batch=512):
    """Return boolean decisions, number of branch solves, and solver-path wall time."""
    labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    if len(first.references[0]) != len(second.references[0]):
        raise ValueError('Warm start requires an identical ordered reference library')
    start = perf_counter()
    decisions, routed, certain_reject, certain_accept = [], 0, 0, 0
    for left in range(0, len(labels), batch):
        rows = slice(left, left + batch)
        cls = labels[rows]
        a, w = first.min_score(*first.coefficients(query_first[rows], cls), cls)
        flagged = a > cuts[0]
        if screen:
            # Each retained label and ordering must match the first reference library.
            undecided = torch.where(~flagged)[0]
            certain_reject += int(flagged.sum())
            if len(undecided):
                right = torch.as_tensor(query_second[rows])[undecided]
                gram, linear, constant = second.coefficients(right, cls[undecided])
                _, upper = feasible_bound(gram, linear, constant, w[undecided])
                # Numerical issues near a decision boundary fall through to the exact baseline solve.
                accept = upper + 1e-8 * (upper.abs() + 1) <= cuts[1]
                certain_accept += int(accept.sum())
                pending = ~accept
                if bool(pending.any()):
                    v, _ = second.min_score(gram[pending], linear[pending], constant[pending], cls[undecided[pending]])
                    flagged[undecided[pending]] = v > cuts[1]
                    routed += len(v)
        else:
            v, _ = second.min_score(*second.coefficients(query_second[rows], cls), cls)
            flagged |= v > cuts[1]
            routed += len(v)
        decisions.append(flagged.numpy())
    if screen and routed + certain_accept + certain_reject != len(labels):
        raise ValueError('Certificate and fallback paths do not account for every query')
    return (np.concatenate(decisions), dict(first_solved=len(labels), second_solved=routed,
                 certain_reject=certain_reject, certain_accept=certain_accept,
                 elapsed_seconds=perf_counter()-start))
