"""A change of coordinates with analytically conserved detail log density."""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "r093_activation_integration"))
import integrate93 as inputs
from integrate93 import (np, torch, check, read, write, digest, save, old, archive, paced,
                         prior, flow, normal, validate, calibrate, load_scores, hash_array, FIELDS)

P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT, T, DEV = ROOT/P["output"], P["train"], P["device"]
N = P["steps"]
check(P["reference"] == inputs.P["reference"] and sorted(P["permutation"]) == list(range(1,N+1)), "scope")


def signature(final=False):
    files = [HERE/x for x in ("protocol.yaml", "field98.py", "fit98.py")]
    if final:
        files += [HERE/"run98.py", HERE/"score98.py"]
    files += [prior.HERE/"inputs91.py", prior.HERE/"report91.py", inputs.HERE/"integrate93.py"]
    return {str(k.relative_to(ROOT)): digest(k) for k in files}


def prepare():
    _, stats, _ = flow.trained()
    return {f"{base}_{s}": stats[f"{base}_{s}"] for base in ("deep", "signed")
            for s in ("mu", "sd", "inv", "means")}


def tensor(x):
    return torch.as_tensor(x, device=DEV, dtype=torch.float32)



nn = torch.nn
F = torch.nn.functional


def basis():
    # Split a 4x4 orthonormal DCT into 12 retained and four moving modes.
    i = np.arange(4)
    a = np.cos(np.pi*i[:, None]*(i[None, :]+.5)/4)/np.sqrt(2.)
    a[0] /= np.sqrt(2.)
    pairs = sorted([(k,j) for k in i for j in i],key=lambda p: min(p) >= 2)
    b = np.stack([np.outer(a[k], a[j]) for k,j in pairs])
    np.testing.assert_allclose(b.reshape(16,16)@b.reshape(16,16).T,np.eye(16),atol=1.e-12)
    return tensor(b[:,None])


def statistics(x):
    transform = basis()
    total = torch.zeros(16,device=DEV,dtype=torch.float64)
    moment = torch.zeros_like(total)
    for b in torch.from_numpy(x).split(48):
        y = F.conv2d(b.to(DEV),transform,stride=4)
        total += y.sum((0,2,3),dtype=torch.float64)
        moment += y.square().sum((0,2,3),dtype=torch.float64)
    n = len(x)*32*32
    mu = total/n
    sd = torch.sqrt(moment/n-mu.square())
    return {"dct_mu":mu.cpu().numpy(),"dct_sd":sd.cpu().numpy()}


def turn(z, theta):
    """An exact time map with inverse at -theta. Pair consecutive detail channels."""
    a,b,c,d = z.unbind(dim=1)
    Jz = torch.stack((-b,a,-d,c),1)
    return z*theta.cos()+Jz*theta.sin()


class Field(nn.Module):
    def __init__(self, par):
        super().__init__()
        self.register_buffer("basis",basis())
        self.register_buffer("mu",tensor(par["dct_mu"]).view(1,-1,1,1))
        self.register_buffer("sd",tensor(par["dct_sd"]).view(1,-1,1,1))
        w = T["channels"]
        self.encoder = nn.Sequential(nn.Conv2d(12,w,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(w,w,3,padding=1),nn.SiLU())
        self.affine = nn.Conv2d(w,8,1)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(w+2,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,2,1))
            for _ in range(T["couplings"])])
        for last in [self.affine]+[layer[-1] for layer in self.layers]:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def decompose(self,x):
        return (F.conv2d(x,self.basis,stride=4)-self.mu)/self.sd

    def compose(self, coeff):
        return F.conv_transpose2d(coeff*self.sd+self.mu,self.basis,stride=4)

    def context(self, stationary):
        r = self.encoder(stationary)
        mean, raw = self.affine(r).chunk(2,1)
        return r, mean, F.softplus(raw)+T["min_sigma"]

    def couple(self, v, r, inverse=False):
        # Alternating additive shears have Jacobian determinant one.
        a,b = v.chunk(2,1)
        index = list(range(len(self.layers)))
        for j in reversed(index) if inverse else index:
            cond = torch.cat((r, a if j%2 else b),1)
            shift = self.layers[j](cond)
            if inverse:
                shift = -shift
            if j%2:
                b = b + shift
            else:
                a = a + shift
        return torch.cat((a,b),1)

    def encode(self,d,ctx):
        r,mu,sd = ctx
        return self.couple((d-mu)/sd,r)

    def decode(self,z,ctx):
        r,mu,sd = ctx
        return mu+sd*self.couple(z,r,True)

    def energy(self,z,ctx):
        # Per moving coefficient, up to a fixed additive constant.
        return (.5*z.square()+ctx[-1].log()).mean((1,2,3))

    def forward(self,coeff):
        ctx = self.context(coeff[:,:12])
        z = self.encode(coeff[:,12:],ctx)
        return self.energy(z,ctx)
