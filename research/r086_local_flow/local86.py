"""One image at a time. The fixed resampling operation is shared by all candidate representations."""
import csv
import sys
import hashlib
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
C, A = P["inference"], P["sampler"]
for name, h in P["bind"].items():
    if hashlib.sha256((ROOT/P["distribution"]/name).read_bytes()).hexdigest() != h:
        raise ValueError(name)
sys.path[:0] = [str(ROOT/P[k]) for k in ("distribution","resampling")]
import common85 as prev
from common85 import base, np, torch, read, write, digest, check, calibrate, indices, S
from calibrate85 import frozen
import base071 as prior
from fit071 import learned, saved
from probes071 import proj_draws, plans
from data058 import encode

SCORES = ["local_transport","local_deep","local_displacement","local_fixed","local_hidden",
          "local_linear","local_flow84","local_signed","local_early","scalar","local_raw",
          "transport","hidden_same_scale","hidden","unweighted","hidden_unweighted","md_signed"]
DEVICE = C["device"]


def save(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signature():
    return dict(code={k:digest(HERE/k) for k in ("protocol.yaml","local86.py","calibrate86.py")},
                sampler=prior.train_sign(), network=digest(saved(A["seed"],A["name"])),
                distribution=digest(prev.OUT/"lock.json"), classifier=prior.INFO["weight"],
                manifest=prior.INFO["digest"])


def local_ratio(v):
    """v has shape (batch, original+replicates, features...)."""
    v = v.flatten(2)
    observed, copies = v[:,0], v[:,1:]
    numerator = (observed-copies.mean(1)).square().mean(1)
    spread = copies.var(1,correction=1).mean(1)
    k = copies.shape[1]
    eps = C["eps"]
    return torch.log(numerator+eps)-torch.log((1+1/k)*spread+eps),numerator,spread


def held_class(label):
    return label[:,0:1].expand_as(label)


def as_tensor(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


class Detector:
    def __init__(self):
        prior.setup(A["seed"])
        check(DEVICE == prior.DEV and C["thermal_limit"] == prior.R["thermal_limit"],"device")
        check(A["seed"] == prior.T["seeds"][0] and A["sha"] == digest(saved(A["seed"],A["name"])), "seed")
        check(prior.OP["proj"]["draws"] == A["draws"] and prior.OP["proj"]["seed"] == A["noise_seed"],
              "resampler")
        self.classifier = prior.checked_model()
        self.sampler = learned(A["seed"],A["name"])
        self.draws = plans(DEVICE)["proj"]
        (nets,par,(oldnet,oldpar),var),_ = frozen()
        self.flow = nets["transport"].float().to(DEVICE)
        self.original = oldnet["flow"].float().to(DEVICE)
        self.p = {k:as_tensor(par[k]) for k in ("mu","sd","means","within_basis","within_attenuation")}
        self.early = {k:as_tensor(oldpar[k]) for k in ("center","scale","signed_mu","signed_sd",
                                                       "signed_means","signed_inv")}
        self.t = as_tensor(prev.TS)[None,:,None]
        self.u = as_tensor(base.TIMES)[None,:,None]
        self.noise = as_tensor(prev.pairs(prev.F["score_noise_seed"]))
        self.std = {k:as_tensor(v).sqrt() for k,v in var.items()}

    def vector(self,x,cls):
        # Average predicted endpoints on two opposite Gaussian paths.
        signal = x[:,None]*self.t
        noise = self.noise*(1-self.t)
        c = cls.reshape(-1,1)
        return (self.flow(signal+noise,self.t,c)+self.flow(signal-noise,self.t,c))/2-x[:,None]

    def analytic(self,x,cls):
        delta = x-self.p["means"][cls.flatten()]
        u = self.p["within_basis"]
        residual = ((delta@u)[:,None]*self.p["within_attenuation"])@u.T
        return residual/self.std["gaussian"]

    def observations(self,a,b,signed,cls):
        n,m = cls.shape
        result, aux = {}, {}
        def group(x):
            return x.reshape(n,m,-1)
        def measure(name,x):
            val,d,v = local_ratio(group(x))
            result["local_"+name] = val
            if name in ("deep","transport","displacement"):
                aux["dist_"+name],aux["spread_"+name] = d,v
            if name=="transport":
                result["local_raw"] = d
        v = b-a
        measure("early",a)
        measure("deep",b)
        measure("signed",signed)
        measure("displacement",v)
        x = (v-self.p["mu"])/self.p["sd"]
        original = self.vector(x,cls)
        standard = original/self.std["transport"]
        measure("transport",standard)
        measure("fixed",self.vector(x,held_class(cls))/self.std["transport"])
        measure("linear",self.analytic(x,cls))
        uncond = self.vector(x,torch.full_like(cls,prev.K))
        measure("hidden",uncond/self.std["marginal"])
        state = a[:,None]+self.u*v[:,None]
        z = (state-self.early["center"])/self.early["scale"]
        measure("flow84",(self.original(z,self.u)-v[:,None])/self.std["original"])
        error = group(standard).square().mean(-1)
        aux["path_energy"] = error
        result["scalar"] = (error[:,0]-error[:,1:].mean(1))/error[:,1:].std(1).clamp_min(C["eps"])
        result["transport"] = error[:,0]
        for name, vec in (("hidden",uncond/self.std["marginal"]),
                          ("hidden_same_scale",uncond/self.std["transport"]),
                          ("unweighted",original),("hidden_unweighted",uncond)):
            result[name] = group(vec)[:,0].square().mean(1)
        f = self.early
        q = (group(signed)[:,0]-f["signed_mu"])/f["signed_sd"]-f["signed_means"][cls[:,0]]
        result["md_signed"] = ((q@f["signed_inv"])*q).sum(1)
        check(set(result) == set(SCORES),"names")
        return dict(values=torch.stack([result[k] for k in SCORES],1),views=cls,**aux)

    @torch.inference_mode()
    def batch(self,images):
        copies,_ = proj_draws(images,self.sampler,self.draws)
        obs = torch.cat([images[:,None],copies],1)
        rec = [encode(self.classifier,part) for part in obs.flatten(0,1).split(C["view_batch"])]
        a,b,s,z = [torch.cat([item[k] for item in rec]) for k in ("early","deep","signed","z")]
        cls = z.argmax(1).view(*obs.shape[:2])
        out = self.observations(a,b,s,cls)
        out["image_rms"] = (copies-images[:,None]).square().flatten(1).mean(1).sqrt()
        return {k:v.cpu().numpy() for k,v in out.items()}

    def run(self,x,pace):
        prior.validate(x)
        batches=[]
        for chunk in torch.from_numpy(x).split(C["batch"]):
            with prior.paced(pace):
                batches.append(self.batch(chunk.to(DEVICE)))
        out = {k:np.concatenate([p[k] for p in batches]) for k in batches[0]}
        check(all(np.isfinite(v).all() for v in out.values()),"invalid output")
        return out
