"""Diagnostic: repeat the m128 pilot with the earlier MSTAR ResNet18 classifier only."""
from fit103 import (nn, base, init, samples, sampler, OUT, HERE, P, sha, save,
                    Score, estimate, torch, np, forward, DEV, verify)
from evaluate103 import inspect,E,BS,torchattacks
from report103 import load, indices, auc


class Original(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=base.classify('mstar','resnet18',base.Source('mstar'))
        assert self.net.classes==base.read(OUT/'m128/data.json')['labels']
        self.net.backbone.layer4[1].register_forward_hook(self.hook)

    def hook(self,layer,x,out):
        self.feature=out.mean((-2,-1))

    def forward(self,x,features=False):
        z=self.net(x)
        return (self.feature,z) if features else z


def compare(file):
    _,a=load('m128','resnet18')
    with np.load(file) as f:
        b=dict(f)
    np.testing.assert_array_equal(a['label'],b['label'])
    shared=np.intersect1d(indices(a),indices(b))
    results=[]
    for model,v in [('pilot',a),('historical',b)]:
        idx=np.isin(v['attack_ids'],shared)
        x=v['normal_values']
        y=v['attack_values'][idx]
        cuts=base.cuts(x)
        results.append(dict(checkpoint=model,common=len(shared),correct=len(v['attack_ids']),
                        n=len(x),normal_cos=float(np.median(v['normal_cosine'][shared])),
                        attack_cos=float(np.median(v['attack_cosine'][idx])),
                        ratio=float(np.median(y[:,1])/np.median(x[shared,1])),
                        auroc=[float(auc(xx,yy)) for xx,yy in zip(x.T,y.T)],
                        tpr5=(y>cuts).mean(0).tolist()))
    print(results)
    save(OUT/'checkpoint.json',results)


if __name__=='__main__':
    pace=init()
    verify('m128','resnet18')
    dst=OUT/'checkpoint.npz'
    if not dst.exists():
        sets=samples('m128')
        x,y=sets['fit']
        model=Original().eval().requires_grad_(False)
        draw=sampler('m128',x,pace)
        h=forward(model,x,pace)[0]
        stats,_=estimate(h.cpu().numpy(),y.cpu().numpy(),10)
        score=Score(stats)
        x,y=sets['test']
        clean=inspect(model,score,draw,x,pace)
        ids=np.flatnonzero(clean['pred'][:,0]==y.cpu().numpy())
        torch.manual_seed(E['seed'])
        test=torchattacks.PGD(model,eps=E['epsilon_255']/255,alpha=E['alpha_255']/255,
                              steps=E['steps'],random_start=True)
        parts=[]
        for ix in torch.as_tensor(ids,device=DEV).split(BS):
            with base.paced(pace):
                parts.append(test(x[ix],y[ix]).detach())
        z=torch.cat(parts)
        assert (z-x[ids]).abs().max()<=E['epsilon_255']/255+1.e-6 and z.min()>=0 and z.max()<=1
        obs=inspect(model,score,draw,z,pace)
        ok=obs['pred'][:,0]!=y[ids].cpu().numpy()
        np.savez_compressed(dst,label=y.cpu().numpy(),attack_ids=ids,success=ok,
                           **{'normal_'+k:v for k,v in clean.items()},**{'attack_'+k:v for k,v in obs.items()})
        save(OUT/'checkpoint_source.json',dict(sha=sha(dst),classifier=base.model_hash('mstar','resnet18'),
            pilot=sha(OUT/'m128/resnet18/lock.json'),code=sha(HERE/'checkpoint103.py')))
    check=base.read(OUT/'checkpoint_source.json')
    assert check['sha']==sha(dst) and check['pilot']==sha(OUT/'m128/resnet18/lock.json')
    compare(dst)
