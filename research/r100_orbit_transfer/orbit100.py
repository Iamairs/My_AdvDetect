"""Both r099 paths with the same field of speeds per spatial location for every RGB plane."""
from base100 import (np, torch, field, orbit, G, P, H, R, DEV, OUT, hash_array, check, source, scope,
                     frozen_field, checked_source, check_x, paced, read, digest)
from fit88 import Detector as OldDetector


def norm(x):
    return x.square().sum(-1)


class Views:
    def __init__(self,ds):
        self.ds = ds
        self.size = P["sizes"][ds]
        self.field,self.sha = frozen_field(ds)
        r = self.size//4
        rng = np.random.default_rng(H["seed"])
        self.speed = torch.as_tensor(rng.integers(1,G,size=(2,r,r)),device=DEV)
        self.speed_sha = hash_array(self.speed.cpu().numpy())
        self.steps = torch.arange(1,G,device=DEV)

    def prepare(self,x):
        c = self.field.decompose(x.flatten(0,1).unsqueeze(1))
        return c[:,:12],c[:,12:]

    def move(self,parts,mode):
        keep,z = parts
        if mode=="flow":
            ctx = self.field.context(keep)
            z = self.field.encode(z,ctx)
        else:
            check(mode=="scaled","coordinate choice")
        rot = orbit.Orbit.move(self,z,self.steps).flatten(0,1)
        def repeat(v):
            return v.unsqueeze(1).expand(-1,G-1,-1,-1,-1).flatten(0,1)
        d = rot if mode=="scaled" else self.field.decode(rot,tuple(map(repeat,ctx)))
        return self.field.compose(torch.cat((repeat(keep),d),1))

    def generate(self,x,parts,mode):
        raw = self.move(parts,mode).view(len(x),x.shape[1],G-1,self.size,self.size).transpose(1,2)
        clip = ((raw<0)|(raw>1)).float().mean((1,2,3,4))
        v = raw.clamp(0,1)
        rms = (v-x[:,None]).square().mean((1,2,3,4)).sqrt()*255
        return v,clip,rms

    @torch.inference_mode()
    def test(self,x):
        first = x[:1,:1]
        v = self.prepare(x)
        z = self.field.encode(v[1],self.field.context(v[0]))
        a = orbit.Orbit.move(self,z,[1])[:,0]
        b = orbit.Orbit.move(self,a,[G-1])[:,0]
        torch.testing.assert_close(b,z,atol=1.e-5,rtol=1.e-5)
        v0 = self.prepare(first)
        torch.testing.assert_close(self.field.compose(torch.cat(v0,1)),first,atol=1.e-6,rtol=1.e-5)
        for mode in H["modes"]:
            mono,_,_ = self.generate(first,v0,mode)
            arg = first.expand(-1,3,-1,-1).contiguous()
            rgb,_,_ = self.generate(arg,self.prepare(arg),mode)
            torch.testing.assert_close(rgb,mono.expand_as(rgb),atol=1.e-5,rtol=1.e-5)
            check(float((mono-first.unsqueeze(1)).abs().max())>0,"empty transformation")


class Detector:
    def __init__(self,src,name,views):
        self.src,self.ds,self.name,self.views = src,src.ds,name,views
        self.path,self.lock = checked_source(src,name)
        self.encoder = OldDetector(src,name,None)
        self.max_forward = R["max_forward"][src.ds]
        self.batch = R["views_batch"][src.ds]
        with np.load(self.path/"params.npz",allow_pickle=False) as f:
            mu,sd,covinv = [f["h_"+k] for k in ("means","sd","precision")]
        factor = np.linalg.cholesky((covinv+covinv.T)/2)
        self.sd = field.tensor(sd)
        self.means = field.tensor(mu)
        self.factor = field.tensor(factor)
        check(self.means.shape==(src.count,len(sd)) and (sd>0).all(),"feature scale")

    def embed(self,x):
        records = [self.encoder.forward(a) for a in x.split(self.max_forward)]
        return tuple(torch.cat([r[k] for r in records]) for k in ("h","z"))

    @torch.inference_mode()
    def predict(self,x):
        check_x(x,self.ds)
        labels = []
        for a in torch.from_numpy(x).split(self.max_forward):
            with paced(self.src.pace):
                labels.append(self.embed(a.to(DEV))[1].argmax(-1).cpu().numpy())
        return np.concatenate(labels)

    def scores(self,x):
        n = len(x)
        f0,logits = self.embed(x)
        y0 = logits.argmax(-1)
        top = logits.topk(2,dim=1).values
        md = norm(((f0-self.means[y0])/self.sd)@self.factor)
        out = dict(ordinary_md=md,low_margin=top[:,1]-top[:,0])
        aux = dict(pred=y0)
        parts = self.views.prepare(x)
        for mode in H["modes"]:
            views,clip,rms = self.views.generate(x,parts,mode)
            h,z = self.embed(views.flatten(0,1))
            y = z.argmax(1).reshape(n,G-1)
            h = h.reshape(n,G-1,-1)
            shift = (h-f0[:,None])/self.sd
            offset = (self.means[y0][:,None]-self.means[y])/self.sd
            both = shift+offset
            base,adjusted = shift@self.factor,both@self.factor
            name = mode+"_"
            out[name+"one"] = norm(adjusted[:,0])
            for k in H["lengths"]:
                idx = [0,-1] if k==3 else slice(None)
                # The centroid includes the starting point, whose displacement is zero.
                out[name+str(k)] = norm(adjusted[:,idx].sum(1)/k)
                out[name+"held_"+str(k)] = norm(base[:,idx].sum(1)/k)
                out[name+"switch_"+str(k)] = (y[:,idx]!=y0[:,None]).float().mean(1)
            aux[name+"choices"] = y
            aux[name+"rms"] = rms
            aux[name+"clip"] = clip
            a,b = base[:,0],base[:,-1]
            aux[name+"cos"] = torch.nn.functional.cosine_similarity(a,b,dim=1)
            aux[name+"energy"] = .5*(norm(a)+norm(b))
        return list(out),dict(values=torch.stack(list(out.values()),1),**aux)

    @torch.inference_mode()
    def run(self,images,batch=None):
        check_x(images,self.ds)
        packs = []
        for a in torch.from_numpy(images).split(batch or self.batch):
            with paced(self.src.pace):
                names,block = self.scores(a.to(DEV))
                packs.append({k:v.cpu().numpy() for k,v in block.items()})
        result = {k:np.concatenate([b[k] for b in packs]) for k in packs[0]}
        check(all(np.isfinite(v).all() for v in result.values()),"finite readings")
        for m in H["modes"]:
            for k in H["lengths"]:
                key = m+"_"+str(k)
                same = result["values"][:,names.index(m+"_switch_"+str(k))]==0
                np.testing.assert_allclose(result["values"][same,names.index(key)],
                                           result["values"][same,names.index(m+"_held_"+str(k))],
                                           rtol=1.e-5,atol=1.e-6)
        return names,result
