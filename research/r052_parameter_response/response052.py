"""Parameter derivatives for logit outputs and exact forward passes at perturbed weights."""
from contextlib import contextmanager
import time

import numpy as np
import torch
from torch.nn import functional as nnf
from torch.func import functional_call

from common052 import D, K, R, data, require


class Pace(data.Pace):
    """Synchronous checks. Rest between groups of kernels without touching laptop settings."""
    def __init__(self):
        super().__init__()
        self.tic = None

    def __call__(self):
        torch.cuda.synchronize()
        if self.tic is not None:
            delay = min(R["max_rest"],max(R["min_rest"],R["wait_factor"]*(time.perf_counter()-self.tic)))
        else:
            delay = R["initial_rest"]
        self.rest += delay
        time.sleep(delay)
        super().__call__()
        self.tic = time.perf_counter()


def orthogonal(weight, generator):
    # Generate in CPU FP64 for identical directions regardless of execution device.
    w = weight.detach().cpu().double().flatten(1)
    v = torch.randn(w.shape, dtype=w.dtype, generator=generator)
    energy = (w*w).sum(1,keepdim=True)
    require(torch.all(energy>0).item(), "empty filter")
    v -= ((w*v).sum(1,keepdim=True)/energy)*w
    v *= (energy/(v*v).sum(1,keepdim=True)).sqrt()
    return v.reshape(weight.shape).to(weight)


class Probe:
    def __init__(self, net):
        require(not net.training and not any(p.requires_grad for p in net.parameters()),"freeze")
        self.net = net
        modules = dict(net.backbone.named_modules())
        self.layers = [modules[name] for name in K["layers"]]
        require([m.out_channels for m in self.layers]==K["channels"], "convolution widths")
        require(all(m.bias is None and m.groups==1 and m.padding_mode=="zeros"
                    for m in self.layers), "unsupported convolution")
        rng = torch.Generator().manual_seed(K["basis_seed"])
        self.basis = [orthogonal(m.weight,rng) for m in self.layers]
        self.cut = np.cumsum([0,*K["channels"]])

    @contextmanager
    def inject(self, coeff, feature):
        handles = []
        def hook(pos):
            first, last = self.cut[pos:pos+2]
            def apply(module, inputs, output):
                # For each image exactly W + alpha*B + beta*W, prior to frozen batch norm.
                basis = nnf.conv2d(inputs[0], self.basis[pos], None, module.stride, module.padding,
                                   module.dilation, module.groups)
                a,b = coeff[:,:,first:last,None,None].unbind(1)
                return output*(1+b) + basis*a
            return apply
        try:
            for i,m in enumerate(self.layers):
                handles.append(m.register_forward_hook(hook(i)))
            def save_features(module, inputs):
                feature.append(inputs[0].detach())
            handles.append(self.net.backbone.fc.register_forward_pre_hook(save_features))
            yield
        finally:
            for h in handles:
                h.remove()

    def virtual(self,x,coeff):
        require(len(x)==len(coeff) and tuple(coeff.shape[1:])==(2,D), "coefficient shape")
        feature = []
        with self.inject(coeff,feature):
            z = self.net(x)
        return z,feature[0]

    @torch.no_grad()
    def explicit(self,x,coeff):
        """Independent implementation using literal convolution weights shared by the batch."""
        weights = {}
        for i, (name, mod, basis) in enumerate(zip(K["layers"],self.layers,self.basis,strict=True)):
            p,q = self.cut[i:i+2]
            a,b = coeff[:,p:q,None,None,None].unbind(0)
            weights["backbone."+name+".weight"] = mod.weight*(1+b) + basis*a
        return functional_call(self.net, weights, (x,))

    @torch.enable_grad()
    def derivative(self,x):
        factor = x.new_zeros((len(x),2,D),requires_grad=True)
        z,h = self.virtual(x,factor)
        # No cross-image terms in eval mode. One reverse pass per logit produces batch gradients.
        rows = [torch.autograd.grad(z[:,i].sum(),factor,retain_graph=i+1<z.shape[1])[0]
                for i in range(z.shape[1])]
        return z.detach(),h,torch.stack(rows,1)


def capture(probe,x,pace):
    t = time.perf_counter()
    n, b = len(x), R["batch"]
    result = {}
    device = next(probe.net.parameters()).device
    for start in range(0,n,b):
        sl = slice(start,min(n,start+b))
        pace()
        batch = torch.as_tensor(x[sl],device=device)
        z,h,j = probe.derivative(batch)
        d = {"z":z,"head":h,"kernel":j[:,:,0],"gain":j[:,:,1]}
        for name,value in d.items():
            if name not in result:
                result[name] = np.empty((n,*value.shape[1:]),dtype=np.float32)
            result[name][sl] = value.cpu().numpy()
        if start==0 or sl.stop==n or sl.stop%(b*12)==0:
            print(f"responses {sl.stop}/{n} {time.perf_counter()-t:.1f}s peak {pace.maximum}C",
                  flush=True)
    require(all(np.isfinite(v).all() for v in result.values()), "non-finite response")
    return result
