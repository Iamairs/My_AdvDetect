"""Export independent readouts. Only the compact detector and normal data are used when building."""
from typing import List
import yaml

from local86 import (np, torch, P, HERE, OUT, prev, prior, base, C, DEVICE, read, write, check, digest,
                     frozen, calibrate, learned, plans, A)
from contrasts86 import locked, NAMES, DST
from torch import nn, Tensor
from torch.nn import functional as F

CFG=yaml.safe_load((HERE/"compact.yaml").read_text(encoding="utf-8"))
FOLDER=OUT/CFG["output"]
METHODS=["matrix","neural","ridge","center","uncentered","midpoint_matrix"]
VIEWS=CFG["replay"]["views"]


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32,device=DEVICE)


class Measure(nn.Module):
    """The frozen r071 conditional sampler and single ResNet18. No dependency on old caches at inference."""
    def __init__(self,model,sampler,draws,par):
        super().__init__()
        self.resnet=model.backbone
        self.sampler=sampler
        self.grid=CFG["grid"]
        self.chunk=VIEWS
        self.register_buffer("input_mean",model.input_mean)
        self.register_buffer("input_std",model.input_std)
        self.register_buffer("mean_velocity",tensor(par["mu"]))
        self.register_buffer("scale_velocity",tensor(par["sd"]))
        self.register_buffer("means",tensor(par["means"]))
        self.register_buffer("draws",draws)
        i=torch.arange(CFG["chip_size"]//2,device=DEVICE)
        self.register_buffer("active",((i[:,None]+i)%2==0)[None,None])
        self.register_buffer("sign",tensor([1,-1,-1,1])[None,:,None,None])

    @torch.jit.export
    def sample(self,x:Tensor)->Tensor:
        # Same 2 x 2 row/column constraints and 33-level sampler as probes071.proj_draws.
        p=F.pixel_unshuffle(x,2)
        a,b,c,d=p.chunk(4,1)
        lower=torch.minimum(torch.minimum(a,d),1-torch.maximum(b,c))
        upper=torch.minimum(torch.minimum(b,c),1-torch.maximum(a,d))
        span=(upper+lower).clamp_min(0)
        mid=torch.where(self.active,p+.5*(upper-lower)*self.sign,p)
        m=mid.mean(1,keepdim=True)
        mu=F.avg_pool2d(m,3,1,padding=1,count_include_pad=False)
        second=F.avg_pool2d(mid.square().mean(1,True),3,1,padding=1,count_include_pad=False)
        sd=(second-mu.square()).clamp_min(0).sqrt()+1./float(self.grid)
        context=torch.cat([(mid-mu)/sd,mu*4,sd*10,span*self.active*5,self.active.expand_as(span).float()],1)
        logits=self.sampler(context)
        cdf=logits.softmax(1).cumsum(1).permute(0,2,3,1).contiguous()
        u=self.draws.expand(len(x),-1,-1,-1).contiguous()
        sample=torch.searchsorted(cdf,u).clamp_max(logits.size(1)-1).float()/(logits.size(1)-1)
        sample=sample.permute(0,3,1,2)
        levels=(span*self.grid).round().clamp_min(1)
        step=((sample*levels).round()/levels-.5)*span*self.active
        z=(mid[:,None]+step[:,:,None]*self.sign[:,None]).clamp(0.,1.)
        return F.pixel_shuffle(z.flatten(0,1),2).reshape(len(x),self.draws.size(-1),1,x.size(2),x.size(3))

    def forward(self,x:Tensor):
        images=torch.cat([x[:,None],self.sample(x)],1)
        batch=images.flatten(0,1)
        r=self.resnet
        velocities=torch.jit.annotate(List[Tensor],[])
        labels=torch.jit.annotate(List[Tensor],[])
        for part in torch.split(batch,self.chunk):
            h=r.maxpool(r.relu(r.bn1(r.conv1((part-self.input_mean)/self.input_std))))
            a=r.layer4[0](r.layer3(r.layer2(r.layer1(h))))
            b=r.layer4[1](a)
            velocities.append(b.mean((-1,-2))-a.mean((-1,-2)))
            labels.append(r.fc(r.avgpool(b).flatten(1)).argmax(1))
        xvel=(torch.cat(velocities)-self.mean_velocity)/self.scale_velocity
        pred=torch.cat(labels)
        return xvel.reshape(len(x),images.size(1),-1),pred.reshape(len(x),images.size(1))


class Neural(nn.Module):
    def __init__(self,net,variance):
        super().__init__()
        self.net=net.float().to(DEVICE)
        self.register_buffer("grid",tensor(prev.TS)[None,:,None])
        self.register_buffer("noise",tensor(prev.pairs(prev.F["score_noise_seed"])))
        self.register_buffer("std",tensor(variance).sqrt())

    def forward(self,x:Tensor,y:Tensor)->Tensor:
        state=x.flatten(0,1)[:,None]*self.grid
        noise=self.noise*(1-self.grid)
        label=y.reshape(-1,1)
        a=self.net(state+noise,self.grid,label)
        b=self.net(state-noise,self.grid,label)
        h=(((a+b)/2-x.flatten(0,1)[:,None])/self.std).reshape(len(x),x.size(1),-1)
        return (h[:,0]-h[:,1:].mean(1)).square().mean(1)


def matrices(par,dev_var):
    # Squared Euclidean error, after time-dependent diagonal rescaling, is a fixed quadratic form.
    u=par["within_basis"]
    factors=par["within_attenuation"]
    width=len(u)
    reduced=[]
    for f,var in zip(factors,dev_var):
        operator=(u*f)@u.T
        h=(operator/np.sqrt(var))
        reduced.append((h @ h.T)/width)
    ridge=(u*par["precision"])@u.T/width
    return dict(matrix=np.mean(reduced,axis=0),ridge=ridge,midpoint_matrix=reduced[len(reduced)//2])


def suite(measure,network,matrices,x):
    v,y=measure(x)
    d=v-measure.means[y]
    delta=d[:,0]-d[:,1:].mean(1)
    values=dict(neural=network(v,y),center=delta.square().mean(1),
                uncentered=(v[:,0]-v[:,1:].mean(1)).square().mean(1))
    for key,q in matrices.items():
        values[key]=((delta@q)*delta).sum(1)
    return torch.stack([values[k] for k in METHODS],1),y


def compute(assets,x,pace):
    parts=[]
    for batch in torch.from_numpy(x).split(C["batch"]):
        # Keep arithmetic order at the categorical sampler's rounding ties.
        with prior.paced(pace),torch.inference_mode(),torch.jit.optimized_execution(False):
            val,y=suite(*assets,batch.to(DEVICE))
        parts.append((val.cpu().numpy(),y.cpu().numpy()))
    return {"values":np.concatenate([q[0] for q in parts]),"views":np.concatenate([q[1] for q in parts])}


def assets(meta,where=DEVICE):
    for path,h in meta["files"].items():
        check(digest(FOLDER/path)==h,path)
    models=[]
    for name in ("measure.pt","neural.pt"):
        with (FOLDER/name).open("rb") as f:
            models.append(torch.jit.load(f,map_location=where).eval())
    with np.load(FOLDER/"matrices.npz",allow_pickle=False) as f:
        mats={k:torch.as_tensor(v,device=where,dtype=torch.float32) for k,v in f.items()}
    return *models,mats


def binding():
    return dict(source=digest(DST/"lock.json"),code=digest(HERE/"pack86.py"),
                protocol=digest(HERE/"compact.yaml"))


def load():
    prior.setup(A["seed"])
    rec=read(FOLDER/"lock.json")
    check(rec["binding"]==binding() and rec["methods"]==METHODS,"compact identity")
    return assets(rec),np.asarray(rec["cuts"])


def compare(output,ref):
    np.testing.assert_array_equal(output["views"],ref["views"])
    report={}
    for name,target in [("neural","local_raw"),("matrix","raw_gaussian"),("center","raw_center")]:
        a,b=output["values"][:,METHODS.index(name)],ref["values"][:,NAMES.index(target)]
        np.testing.assert_allclose(a,b,rtol=CFG["replay"]["relative_tol"],atol=CFG["replay"]["absolute_tol"])
        report[name]=float(np.max(abs(a/b-1)))
    return report


def main():
    if (FOLDER/"lock.json").exists():
        print("checked",load()[1])
        return
    expected=locked()
    (nets,par,_,variance),_=frozen()
    prior.setup(A["seed"])
    d=prior.source_data()
    model=prior.checked_model()
    measure=Measure(model,learned(A["seed"],A["name"]),plans(DEVICE)["proj"],par).eval()
    net=Neural(nets["transport"],variance["transport"]).eval()
    mats=matrices(par,variance["gaussian"])
    check(all(np.linalg.eigvalsh(m).min()>0. for m in mats.values()),"metric positivity")
    FOLDER.mkdir(parents=True,exist_ok=True)
    for name,module in (("measure.pt",measure),("neural.pt",net)):
        (FOLDER/name).write_bytes(torch.jit.script(module).save_to_buffer())
    np.savez_compressed(FOLDER/"matrices.npz",**mats)
    np.save(FOLDER/"matrix.npy",mats["matrix"].astype(np.float32),allow_pickle=False)
    files=("measure.pt","neural.pt","matrices.npz","matrix.npy")
    meta=dict(binding=binding(),files={k:digest(FOLDER/k) for k in files},methods=METHODS,
              classes=model.classes,chip_size=CFG["chip_size"],grid=CFG["grid"])
    package=assets(meta)
    calibrated=compute(package,d.clean("cal17"),d.Pace())
    with np.load(DST/"cal17.npz",allow_pickle=False) as ref:
        meta["relative_errors"]=compare(calibrated,ref)
    cuts=calibrate(calibrated["values"])
    for name,source in (("matrix","raw_gaussian"),("neural","local_raw"),("center","raw_center")):
        cuts[METHODS.index(name)]=expected[NAMES.index(source)]
    meta["cuts"]=cuts.tolist()
    meta["cal_fp"]=(calibrated["values"]>cuts).sum(0).tolist()
    np.savez_compressed(FOLDER/"cal17.npz",**calibrated)
    meta["source_scores"]=digest(FOLDER/"cal17.npz")
    write(FOLDER/"lock.json",meta)
    print(METHODS,meta["cuts"],meta["cal_fp"],meta["relative_errors"],flush=True)


if __name__=="__main__":
    main()
