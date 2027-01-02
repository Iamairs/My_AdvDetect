"""Only normal samples in classifier fitting, sampling and calibration."""
import sys, copy, json
from data103 import HERE, OUT, P, sha, save, np
sys.path.insert(0,str(HERE.parent/'r088_cross_classifier'))
import common88 as base
from sample88 import Sampler, objective, predictor
from fit88 import estimate, Detector
from torchvision import models
from torch import nn
import torch
from pathlib import Path

T, A = P['train'], P['sampler']
DEV = base.DEVICE
FILES = dict(resnet18='resnet18-f37072fd.pth',mobilenet_v2='mobilenet_v2-7ebf99e0.pth')


def init():
    base.setup()
    return base.old.source_data().Pace()


def samples(ds):
    path = OUT/ds
    meta = json.loads((path/'data.json').read_text(encoding='utf-8'))
    assert meta['code']==[sha(HERE/'protocol.yaml'),sha(HERE/'data103.py')] and meta['sha']==sha(path/'normal.npz')
    with np.load(path/'normal.npz') as f:
        x,y = torch.as_tensor(f['x'],device=DEV).float()/255, torch.as_tensor(f['y'],device=DEV)
        return {k:(x[f['role']==k],y[f['role']==k]) for k in meta['counts']}


def signature(ds):
    return [sha(p) for p in [HERE/'fit103.py',HERE/'protocol.yaml',OUT/ds/'data.json',
                              base.HERE/'fit88.py',base.HERE/'sample88.py',base.HERE/'common88.py']]


class Classifier(nn.Module):
    def __init__(self,name,n,mu,sd):
        super().__init__()
        self.register_buffer('mu',torch.tensor(float(mu)))
        self.register_buffer('sd',torch.tensor(float(sd)))
        net = getattr(models,name)(weights=None)
        file = Path(torch.hub.get_dir())/'checkpoints'/FILES[name]
        self.origin = sha(file)
        assert self.origin.startswith(file.stem.split('-')[-1])
        net.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
        if name=='resnet18':
            self.net = nn.Sequential(*list(net.children())[:-1],nn.Flatten())
            dim = net.fc.in_features
        else:
            self.net = nn.Sequential(net.features,nn.AdaptiveAvgPool2d(1),nn.Flatten())
            dim = net.last_channel
        self.head = nn.Linear(dim,n)

    def forward(self,x,features=False):
        h = self.net(((x-self.mu)/self.sd).expand(-1,3,-1,-1))
        z = self.head(h)
        return (h,z) if features else z


def sampler(ds,x,pace):
    folder = OUT/ds
    torch.manual_seed(A['seed'])
    net = predictor('proj').to(DEV)
    f=folder/'sampler.pt'
    if (folder/'sampler.json').exists():
        v=base.read(folder/'sampler.json')
        assert v['sig']==signature(ds) and v['sha']==sha(f)
        net.load_state_dict(torch.load(f,weights_only=True))
    else:
        opt=torch.optim.AdamW(net.parameters(),lr=A['lr'])
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,A['steps'])
        loss_hist=[]
        for j in range(A['steps']):
            with base.paced(pace):
                opt.zero_grad(set_to_none=True)
                idx=torch.randint(len(x),(A['batch'],),device=DEV)
                loss=objective(net,x[idx],int(torch.randint(2,()).item()))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
                opt.step()
                sched.step()
                loss_hist.append(float(loss.detach()))
        torch.save(net.state_dict(),f)
        save(folder/'sampler.json',dict(sig=signature(ds),sha=sha(f),loss=loss_hist))
    obj=Sampler('mstar',net.eval().requires_grad_(False))
    w=x.shape[-1]//2
    obj.u=torch.rand((1,w,w,A['draws']),generator=torch.Generator(device=DEV).manual_seed(A['seed_draws']),device=DEV)
    copies=obj(x[:2])
    assert copies.min()>=0 and copies.max()<=1
    for axis in (-1,-2):
        assert (copies-x[:2,None]).unfold(axis,2,2).sum(-1).abs().max()<5.e-7
    return obj


@torch.no_grad()
def forward(model,x,pace):
    data=[]
    for part in x.split(64):
        with base.paced(pace):
            data.append(model(part,True))
    return tuple(torch.cat(v) for v in zip(*data))


class Score:
    def __init__(self,params):
        self.params={'h_'+k:torch.as_tensor(v,dtype=torch.float32,device=DEV) for k,v in params.items()}
    def __call__(self,h,pred):
        d=Detector.scores(self,h,pred,'h')
        return torch.stack([d[k] for k in ['within_md','held_md','ordinary_md']],1)


@torch.no_grad()
def observe(model,score,x,copies,pace):
    v=torch.cat((x[:,None],copies),dim=1)
    h,z=(a.unflatten(0,v.shape[:2]) for a in forward(model,v.flatten(0,1),pace))
    pred=z.argmax(2)
    return score(h,pred).cpu().numpy(),pred.cpu().numpy(),h


def train(ds,name,sets,draw,pace):
    folder=OUT/ds/name
    folder.mkdir(exist_ok=True)
    if (folder/'lock.json').exists():
        verify(ds,name)
        return
    x,y=sets['fit']
    d,l=sets['dev']
    n=int(y.max())+1
    torch.manual_seed(P['seed'])
    model=Classifier(name,n,x.mean(),x.std()).to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=T['lr'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T['epochs'])
    history=[]
    best=-1
    for j in range(T['epochs']):
        model.train()
        for idx in torch.randperm(len(x),device=DEV).split(T['batch']):
            with base.paced(pace):
                opt.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(model(x[idx]),y[idx])
                loss.backward()
                opt.step()
        sch.step()
        model.eval()
        acc=float((forward(model,d,pace)[1].argmax(1)==l).float().mean())
        history.append(acc)
        if acc>best:
            best=acc
            state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    torch.save(state,folder/'classifier.pt')
    h,z=forward(model,x,pace)
    params,dead=estimate(h.cpu().numpy(),y.cpu().numpy(),n)
    np.savez(folder/'stats.npz',**params)
    score=Score(params)
    values=[]
    for b in sets['cal'][0].split(P['test']['batch']):
        values.append(observe(model,score,b,draw(b),pace)[0])
    v=np.concatenate(values)
    assert np.isfinite(v).all()
    np.save(folder/'cal.npy',v)
    hashes={k:sha(folder/k) for k in ['classifier.pt','stats.npz','cal.npy']}
    save(folder/'lock.json',dict(sig=signature(ds),files=hashes,draw=sha(folder.parent/'sampler.json'),
        origin=model.origin,acc=history,epoch=history.index(best)+1,train_acc=float((z.argmax(1)==y).float().mean()),
        cuts=base.cuts(v,True).tolist(),n=n,dead=dead,torch=str(torch.__version__)))
    print(ds,name,'dev',np.round(history,3),'peak',pace.maximum,flush=True)


def verify(ds,name):
    p=OUT/ds/name
    spec=base.read(p/'lock.json')
    assert spec['sig']==signature(ds) and spec['draw']==sha(p.parent/'sampler.json')
    assert all(sha(p/f)==h for f,h in spec['files'].items())
    np.testing.assert_array_equal(spec['cuts'],base.cuts(np.load(p/'cal.npy'),True))
    return spec


if __name__=='__main__':
    pace=init()
    for ds in sys.argv[1:] or P['datasets']:
        sets=samples(ds)
        draw=sampler(ds,sets['fit'][0],pace)
        print(ds,'sampler ready',flush=True)
        for name in T['models']:
            train(ds,name,sets,draw,pace)
