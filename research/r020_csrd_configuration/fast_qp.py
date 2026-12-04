"""Certified active-set simplex solver for the isolated configuration sweep."""
import numpy as np
import torch
from numba import njit


@njit
def solve_active(gram, linear):
    size = len(linear)
    first, initial = 0, np.inf
    for i in range(size):
        val = gram[i,i]-2*linear[i]
        if val < initial:
            first, initial = i,val
    weight = np.zeros(size)
    weight[first] = 1.
    active = np.empty(size,np.int64)
    active[0] = first
    count = 1
    for step in range(5*size):
        block = np.empty((count+1,count+1))
        right = np.empty(count+1)
        for i in range(count):
            right[i] = linear[active[i]]
            for j in range(count):
                block[i,j] = gram[active[i],active[j]]
            block[i,count] = 1.
            block[count,i] = 1.
        block[count,count],right[count] = 0.,1.
        optimum = np.linalg.solve(block,right)
        fraction = 1.
        for i in range(count):
            if optimum[i] < -1e-12:
                before = weight[active[i]]
                fraction = min(fraction,before/(before-optimum[i]))
        remaining = 0
        for i in range(count):
            index = active[i]
            updated = weight[index]+fraction*(optimum[i]-weight[index])
            if updated > 1e-12:
                weight[index] = updated
                active[remaining] = index
                remaining += 1
            else:
                weight[index] = 0.
        count = remaining
        if fraction < 1.:
            continue
        grad = -linear.copy()
        for i in range(size):
            for j in range(count):
                index = active[j]
                grad[i] += gram[i,index]*weight[index]
        entering = np.argmin(grad)
        if 2*(np.dot(grad,weight)-grad[entering]) <= 1e-8 or count == size:
            return weight
        in_support = False
        for i in range(count):
            if active[i] == entering:
                in_support = True
        if in_support:
            return weight
        active[count] = entering
        count += 1
    return weight


@njit
def batch_active(grams, linear, classes):
    results = np.empty_like(linear)
    for i in range(len(linear)):
        results[i] = solve_active(grams[classes[i]],linear[i])
    return results


class CertifiedSimplexQP:
    def __init__(self, class_grams):
        self.grams = np.ascontiguousarray(class_grams.detach().double().cpu().numpy())
        self.fallback = 0

    def value(self, gram, linear, constant, classes):
        linear_numpy = np.ascontiguousarray(linear.detach().double().cpu().numpy())
        class_numpy = classes.detach().cpu().numpy()
        w = torch.from_numpy(batch_active(self.grams,linear_numpy,class_numpy)).to(linear)

        def get_gap():
            grad = 2*(torch.bmm(gram,w.unsqueeze(-1)).squeeze(-1)-linear)
            return ((grad*w).sum(-1)-grad.amin(-1)).clamp_min(0)

        w /= w.sum(1,keepdim=True)
        gap = get_gap()
        bad = (gap > 1e-6) | ~torch.isfinite(gap)
        if bad.any():
            import osqp
            from scipy import sparse
            for i in torch.where(bad)[0].tolist():
                matrix = self.grams[class_numpy[i]]
                size = len(matrix)
                solver = osqp.OSQP()
                solver.setup(P=sparse.csc_matrix(2*matrix),q=-2*linear_numpy[i],
                             A=sparse.vstack([sparse.eye(size),np.ones((1,size))],format='csc'),
                             l=np.r_[np.zeros(size),1.],u=np.r_[np.full(size,np.inf),1.],
                             verbose=False,eps_abs=1e-8,eps_rel=1e-8,max_iter=100000,
                             polishing=True,warm_starting=True)
                result = solver.solve(raise_error=False)
                if result.x is None or not np.isfinite(result.x).all():
                    raise ValueError('Failed to obtain finite feasible simplex weights')
                feasible = np.maximum(result.x,0.)
                w[i] = torch.from_numpy(feasible/feasible.sum()).to(linear)
                self.fallback += 1
            gap = get_gap()
        value = (w*(torch.bmm(gram,w.unsqueeze(-1)).squeeze(-1)-2*linear)).sum(-1)+constant
        if not torch.isfinite(value).all() or not torch.isfinite(gap).all():
            raise ValueError('Simplex score or certificate is non-finite')
        return value,w,gap,0
