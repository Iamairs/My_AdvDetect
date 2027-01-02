"""Single-receiver evaluations using the standard torchattacks image benchmark."""
from fit103 import (sys, P, T, A, HERE, OUT, DEV, samples, sampler, Score, observe, base,
                    sha, save, torch, np, Classifier, init, verify, forward)
import torchattacks
from sample88 import checker
from probes071 import polytope

E=P['evaluation']
BS=P['test']['batch']
NAMES=['within_md','held_md','ordinary_md','midpoint_md']


def projection(score, h):
    p=score.params
    sd,inv=p['h_sd'],p['h_precision']
    def inner(a,b):
        return (((a/sd)@inv)*(b/sd)).mean(1)
    l,r=h
    return inner(l,r)/(inner(l,l)*inner(r,r)).sqrt().clamp_min(1.e-20)


@torch.inference_mode()
def observe_batch(model,score,draw,x,pace):
    v=draw(x)
    values,pred,h=observe(model,score,x,v,pace)
    mask=checker(x)
    flat=np.flatnonzero(mask.cpu().numpy())
    j=np.random.default_rng(A['partition']).permutation(flat)[:len(flat)//2]
    part=torch.zeros_like(mask)
    part.flatten()[torch.as_tensor(j,device=DEV)]=True
    part=part.repeat_interleave(2,-1).repeat_interleave(2,-2)
    shifts=[]
    mid=torch.nn.functional.pixel_shuffle(polytope(x,mask)[1],2)
    h1,z1=forward(model,mid,pace)
    mid_h=torch.stack([h[:,0],h1],1)
    mid_p=torch.stack([torch.tensor(pred[:,0],device=DEV),z1.argmax(1)],1)
    mid_score=score(mid_h,mid_p)[:,0].cpu().numpy()
    for m in [part,~part]:
        variants=torch.where(m,v,x[:,None])
        hs,_=forward(model,variants.flatten(0,1),pace)
        shifts.append(h[:,0]-hs.unflatten(0,v.shape[:2]).mean(1))
    return dict(values=np.column_stack([values,mid_score]),pred=pred,
                cosine=projection(score,shifts).cpu().numpy(),
                pixel=((v.mean(1)-x).square().flatten(1).mean(1)*255**2).cpu().numpy())


def inspect(model,score,draw,x,pace):
    rows=[observe_batch(model,score,draw,b,pace) for b in x.split(BS)]
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def signature(ds,name):
    folder=OUT/ds/name
    return [sha(HERE/'evaluate103.py'),sha(folder/'lock.json'),str(torchattacks.__version__)]


def evaluate(ds,name,sets,draw,pace):
    folder=OUT/ds/name
    spec=verify(ds,name)
    sig=signature(ds,name)
    if (folder/'evaluation.json').exists():
        rec=base.read(folder/'evaluation.json')
        assert sig==rec['sig'] and rec['sha']==sha(folder/'scores.npz')
        return
    model=Classifier(name,spec['n'],0.,1.).to(DEV)
    model.load_state_dict(torch.load(folder/'classifier.pt',map_location=DEV,weights_only=True))
    model.eval().requires_grad_(False)
    x,y=sets['test']
    true=y.cpu().numpy()
    pred=forward(model,x,pace)[1].argmax(1)
    hit=(pred==y)
    accuracy=float(hit.float().mean())
    info=dict(sig=sig,n=len(y),accuracy=accuracy,correct=int(hit.sum()),names=NAMES)
    if accuracy < 1/spec['n']+E['min_accuracy_above_chance']:
        np.savez(folder/'scores.npz',label=true,pred=pred.cpu().numpy())
        save(folder/'evaluation.json',dict(**info,skip=True,sha=sha(folder/'scores.npz')))
        print(ds,name,'classifier weak',accuracy,flush=True)
        return
    with np.load(folder/'stats.npz') as f:
        score=Score(dict(f))
    cal=sets['cal'][0]
    def basic(z):
        out=[]
        for b in z.split(BS):
            with torch.inference_mode():
                mid=torch.nn.functional.pixel_shuffle(polytope(b,checker(b))[1],2)
                v=draw(b)
                values,_,_=observe(model,score,b,v,pace)
                m,_,_=observe(model,score,b,mid[:,None],pace)
                out.append(np.column_stack([values,m[:,0]]))
        return np.concatenate(out)
    cv=basic(cal)
    np.testing.assert_allclose(cv[:,:3],np.load(folder/'cal.npy'),rtol=1.e-4,atol=1.e-7)
    cut=base.cuts(cv,True)
    info.update(cuts=cut.tolist())
    torch.manual_seed(E['seed'])
    noise=basic((x+torch.randn_like(x)*E['noise_std_255']/255).clamp(0,1))
    clean=inspect(model,score,draw,x,pace)
    np.testing.assert_array_equal(clean['pred'][:,0],pred.cpu().numpy())
    torch.manual_seed(E['seed'])
    test=torchattacks.PGD(model,eps=E['epsilon_255']/255,alpha=E['alpha_255']/255,
                          steps=E['steps'],random_start=True)
    ids=hit.nonzero().flatten()
    parts=[]
    for ix in ids.split(BS):
        with base.paced(pace):
            parts.append(test(x[ix],y[ix]).detach())
    z=torch.cat(parts)
    assert (z-x[ids]).abs().max()<=E['epsilon_255']/255+1.e-6 and z.min()>=0 and z.max()<=1
    result=inspect(model,score,draw,z,pace)
    keep=result['pred'][:,0]!=true[ids.cpu().numpy()]
    info.update(success=int(keep.sum()),peak=pace.maximum)
    assert info['success']>0
    out={**{'normal_'+k:v for k,v in clean.items()},**{'attack_'+k:v for k,v in result.items()},
         'label':true,'attack_ids':ids.cpu().numpy(),'success':keep,'noise':noise,'cal':cv}
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez_compressed(folder/'scores.npz',**out)
    save(folder/'evaluation.json',dict(**info,skip=False,sha=sha(folder/'scores.npz')))
    print(ds,name,round(accuracy,3),int(keep.sum()),'FPR',np.round((clean['values']>cut).mean(0),3),
          'TPR5',np.round((result['values'][keep]>base.cuts(clean['values'])).mean(0),3),flush=True)


if __name__=='__main__':
    pace=init()
    for ds in sys.argv[1:] or P['datasets']:
        for name in T['models']:
            verify(ds,name)
        sets=samples(ds)
        draw=sampler(ds,sets['fit'][0],pace)
        for name in T['models']:
            evaluate(ds,name,sets,draw,pace)
