"""Negative controls built from the noise scale or spectrum only. No model inputs to their construction."""
import numpy as np
from scipy import fft
from threadpoolctl import threadpool_limits

from common053 import (OUT,B,M,R,Dataset,data,directions,require,setup,fingerprint,identity,
                       read,thresholds,Probe,Pace,classifier,table)
from factors053 import capture,measure

KINDS=("permuted","phase")


def rms(x):
    return np.sqrt(np.mean(x.astype(float)**2,axis=(1,2,3)))


def match_rms(x,d,target):
    # Positive rescaling. Clipped per-pixel magnitude is monotone in scale.
    def apply(scale):
        return np.clip(x+scale[:,None,None,None]*d,0,1).astype(np.float32)
    low,high=np.zeros(len(x)),np.full(len(x),2.)
    require((rms(apply(high)-x)>=target).all(),"insufficient noise range")
    for _ in range(22):
        mid=(low+high)/2
        under=rms(apply(mid)-x)<target
        low=np.where(under,mid,low)
        high=np.where(under,high,mid)
    z=apply((low+high)*.5)
    require(np.isfinite(z).all() and z.min()>=0 and z.max()<=1,"bounds")
    require((abs(rms(z-x)-target)<=B["rms_tol"]*target+1.e-8).all(),"RMS error")
    return z


def magnitude(x):
    a=fft.fft2(x.astype(float),axes=(-2,-1))
    return abs(a)


def spectra(d,r):
    u,v=magnitude(d).reshape(len(d),-1),magnitude(r).reshape(len(d),-1)
    dot=np.einsum("ij,ij->i",u,v)
    return dot/np.maximum(M["floor"],np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))


def randomized(x,d,rng):
    """Permute the residual histogram. Separately retain pre-clipping spectral magnitudes."""
    permuted=np.stack([rng.permutation(v.ravel()).reshape(v.shape) for v in d])
    templates=fft.fft2(rng.normal(size=d.shape),axes=(-2,-1))
    units=templates/np.maximum(abs(templates),M["floor"])
    units[...,0,0]=np.sign(d.mean((2,3)))
    scrambled=fft.ifft2(magnitude(d)*units,axes=(-2,-1)).real
    np.testing.assert_allclose(magnitude(scrambled),magnitude(d),rtol=1.e-7,atol=1.e-9)
    return {k:match_rms(x,z,rms(d)) for k,z in zip(KINDS,(permuted,scrambled),strict=True)}


def path(tag):
    return OUT/"matched"/(tag+".npz")


def binding(tag):
    return dict(identity("matched053.py","factors053.py"),tag=tag)


def run():
    setup()
    reader=Dataset("screen")
    x,ctx=reader.get("normal")
    rng=np.random.default_rng(B["seed"])
    sel=rng.permutation(len(x))[:B["sub_sample"]]
    originals=x[sel]
    base=read("screen")
    target="kernel_all_share"
    v=directions().astype(float)
    limit=thresholds(read("calibration"),target)[0]
    net,pace=Probe(classifier()),Pace()
    rows=[]
    for tag in B["roles"]:
        y,ref=reader.get(tag)
        np.testing.assert_array_equal(ref["ids"],ctx["ids"])
        actual=read("screen",tag)
        displacement=y[sel]-originals
        controls=randomized(originals,displacement,rng)
        md=dict(binding(tag),base=fingerprint(originals),altered=fingerprint(y[sel]),
                controls={k:fingerprint(vv) for k,vv in controls.items()})
        file=path(tag)
        if file.is_file() and file.with_suffix(".json").is_file():
            nums=data.read_pack(file,md)
            np.testing.assert_array_equal(nums["panel_index"],sel)
        else:
            nums=dict(panel_index=sel,ids=ref["ids"][sel],label=ref["label"][sel],
                      success=ref["success"][sel],displacement=rms(displacement),
                      base=base[target][sel],observed=actual[target][sel])
            for key,images in controls.items():
                z,j,_=capture(net,[images],pace)
                nums[key]=measure(j[0,0],v)["share"]
                nums[key+"_spectrum"]=spectra(displacement,images-originals)
                nums[key+"_rms"]=rms(images-originals)
                nums[key+"_pred"]=z[0].argmax(1)
            data.store_pack(file,nums,dict(md,peak_C=pace.maximum))
        for rule,choose in (("all",np.ones(len(sel),bool)),("success",nums["success"])):
            for key in KINDS:
                observed=nums["observed"][choose]
                baseval=nums["base"][choose]
                ctl=nums[key][choose]
                size=nums["displacement"][choose]
                delta=abs(nums[key+"_rms"][choose]-size)
                use=size>0
                rows.append(dict(tag=tag,kind=key,subset=rule,n=choose.sum(),
                                 rms255=np.mean(size)*255,max_rms_error=np.max(delta),
                                 spectrum=np.median(nums[key+"_spectrum"][choose][use]),
                                 geometric=np.exp(np.mean(np.log(observed/baseval))),
                                 control=np.exp(np.mean(np.log(ctl/baseval))),win=mean(observed>ctl),
                                 original_alarm=(baseval>limit).sum(),alarm=(observed>limit).sum(),
                                 noise_alarm=(ctl>limit).sum(),
                                 noise_error=(nums[key+"_pred"][choose]!=nums["label"][choose]).sum()))
        print(tag,rows[-1],flush=True)
    table("matched/summary",rows)


def mean(x):
    return float(np.mean(x))


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        run()
