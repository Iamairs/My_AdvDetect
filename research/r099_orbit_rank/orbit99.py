"""A finite group of deterministic rotations in one image's normalized detail coordinates."""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"r098_conservative_path"))
import field98 as model
from field98 import (np, torch, check, read, write, digest, save, normal, old, archive, inputs,
                     prior, DEV, paced, tensor, validate, hash_array, FIELDS, calibrate, load_scores)
from score98 import Detector
from run98 import frozen as previous

P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT, G = ROOT/P["output"], P["group"]
check(P["reference"] == model.P["reference"] and P["device"] == DEV, "scope")
check(G == 21 and all(n%2 for n in P["subsets"]) and P["subsets"][-1] == G, "group")
check(digest(model.OUT/"lock.json") == P["previous_lock"], "input weights")


def signature():
    files = [HERE/x for x in ("protocol.yaml","orbit99.py","run99.py")]
    return {**model.signature(True), **{str(k.relative_to(ROOT)):digest(k) for k in files}}


def measures(v):
    """D_i is measured relative to the same orbit center whatever the starting point."""
    d = (v-v.mean(1,keepdim=True)).square().sum(2)
    other = d[:,1:].amax(1)
    ratio = (d[:,0]+P["tiny"])/(other+P["tiny"])
    return ratio,d[:,0],d


class Orbit(Detector):
    def __init__(self):
        _, par = previous()
        super().__init__(par)
        rng = np.random.default_rng(P["seed"])
        # Every speed occurs in inverse pairs over the 21 steps. No input-dependent random draw.
        w = rng.integers(1,G,size=(2,32,32))
        self.speed = torch.as_tensor(w,device=DEV)
        self.permutation = torch.as_tensor(np.r_[0, rng.permutation(np.arange(1,G))],device=DEV)

    def move(self,z,index,common=False):
        k = torch.as_tensor(index,device=DEV).reshape(-1,1,1,1)
        speed = 1 if common else self.speed
        t = ((k*speed)%G)*(2*np.pi/G)
        # z = batch x 2 x 2 x 32 x 32 after unflattening.
        a,b = z.unflatten(1,(2,2)).unbind(2)
        c,s = t.cos(), t.sin()
        return torch.stack((a[:,None]*c-b[:,None]*s, a[:,None]*s+b[:,None]*c),3).flatten(2,3)

    def path_views(self,x,common=False):
        fixed,_,z,ctx = self.start(x)
        n, m = len(z), G-1
        moved = self.move(z,torch.arange(1,G,device=DEV),common)
        def repeat(v):
            return v[:,None].expand(-1,m,-1,-1,-1).flatten(0,1)
        coeff = self.field.decode(moved.flatten(0,1),tuple(map(repeat,ctx)))
        arm = self.field.compose(torch.cat((repeat(fixed),coeff),1)).view(n,m,128,128)
        return torch.cat((x,arm.clamp(0,1)),1)

    def encode_path(self,x):
        features = []
        for b in x.flatten(0,1).unsqueeze(1).split(P["split"]):
            features.append(self.net.path(self.net.stem(b),"full"))
        h, signed = [torch.cat(parts).unflatten(0,x.shape[:2]) for parts in zip(*features)]
        logits = self.net.net.fc(h)
        pred = logits.argmax(-1)
        par = self.stat
        center = par["deep_means"][pred]
        raw = (h-h[:,:1])/par["deep_sd"]
        f = par["deep_factor"]
        return dict(raw=raw@f, within=(raw+center[:,:1]-center)@f, pred=pred, logits=logits,
                    signed=signed[:,0], deep=h[:,0])

    @torch.inference_mode()
    def consistency(self,x):
        fixed,d,z,ctx = self.start(x)
        z1 = self.move(z,[1])[:,0]
        back = self.move(z1,[G-1])[:,0]
        restored = self.field.compose(torch.cat((fixed,self.field.decode(back,ctx)),1))
        rel = self.move(self.move(z,[5])[:,0],[8])[:,0]-self.move(z,[13])[:,0]
        norm = (z.square().sum(1)-z1.square().sum(1)).abs().amax()
        err = (restored-x).abs().amax()
        orig = self.encode_path(self.path_views(x))["within"]
        a,b,y = measures(orig)
        u,v,s = measures(orig.index_select(1,self.permutation))
        torch.testing.assert_close(a,u,rtol=1.e-5,atol=1.e-5)
        torch.testing.assert_close(y.index_select(1,self.permutation),s,rtol=1.e-5,atol=1.e-5)
        check(max(float(err),float(rel.abs().max())) < P["tolerance"], "identity or group composition")
        return dict(inverse=float(err),composition=float(rel.abs().max()),max_pair_power_error=float(norm),
                    max_ratio_change=float((a-u).abs().max()))

    @torch.inference_mode()
    def batch(self,x):
        obs = self.encode_path(self.path_views(x))
        raw,within,y = obs["raw"],obs["within"],obs["pred"]
        top = obs["logits"][:,0].topk(2,dim=1).values
        scores = dict(md_signed=self.md(obs["signed"],y[:,0],"signed"),
                      md_deep=self.md(obs["deep"],y[:,0],"deep"),
                      low_margin=top[:,1]-top[:,0], one=within[:,1].square().sum(1),
                      one_raw=raw[:,1].square().sum(1),
                      switch=(y[:,1:] != y[:,:1]).float().mean(1))
        for n in P["subsets"]:
            m = n//2
            v = torch.cat((within[:,:m+1],within[:,-m:]),1)
            scores[f"ratio_{n}"],scores[f"deviation_{n}"],distances = measures(v)
        scores["rank"] = (distances < distances[:,:1]).float().mean(1)
        scores["raw_ratio"],scores["raw_deviation"],_ = measures(raw)
        scores["permuted"] = measures(within.index_select(1,self.permutation))[0]
        common = self.encode_path(self.path_views(x,True))
        scores["common_ratio"],scores["common_distance"],_ = measures(common["within"])
        byte = (x*255).round()/255
        b = self.encode_path((self.path_views(byte)*255).round()/255)
        scores["byte_ratio"],scores["byte_distance"],_ = measures(b["within"])
        row = dict(values=torch.stack(list(scores.values()),dim=1),choices=y,
                   byte_pred=b["pred"][:,0],distances=distances)
        return list(scores),{k:v.cpu().numpy() for k,v in row.items()}

    def run(self,images,pace,batch=None):
        validate(images)
        rows = []
        for chunk in torch.from_numpy(images).split(batch or P["batch"]):
            with paced(pace):
                names, record = self.batch(chunk.to(DEV))
            if rows:
                check(names == keys,"order")
            keys = names
            rows.append(record)
        joined = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        values = joined["values"]
        check(np.isfinite(values).all(),"nonfinite")
        r = joined["distances"]
        ratio = values[:,keys.index("ratio_21")]
        np.testing.assert_array_equal(ratio > 1.,r[:,0] > r[:,1:].max(1))
        np.testing.assert_allclose(ratio,values[:,keys.index("permuted")],rtol=1.e-5,atol=1.e-5)
        return keys,joined
