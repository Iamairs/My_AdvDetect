"""Measure principal angles between the logit-contrast response space and clean quiet directions."""
import numpy as np
from scipy.linalg import helmert
from threadpoolctl import threadpool_limits
import yaml

from common053 import HERE, R, inputs, require, table, keep
import contrast053 as ct
from pilot053 import screen

A=yaml.safe_load((HERE/"angles.yaml").read_text("utf-8"))
METHODS=[A["primary"],*A["secondary"],*A["controls"]]


def spectrum(a,b,r):
    """If columns of V are quiet and Q is an orthonormal response basis, W = Q'VV'Q."""
    contrast=helmert(a.shape[-1])
    full=contrast@a@contrast.T
    val,vec=np.linalg.eigh(full)
    ratio=val[:,0]/val[:,-1]
    rule=A["stability"]
    require(np.all(ratio>rule["min_relative_eigenvalue"]),"insufficient response rank")
    norm=(vec/np.sqrt(val[:,None,:])).swapaxes(1,2)@contrast
    err=np.max(np.abs(norm@a@norm.swapaxes(1,2)-np.eye(contrast.shape[0])),axis=(1,2))
    require(err.max()<=rule["max_gram_error"],"ill-conditioned whitening")
    def project(g):
        eig=np.linalg.eigvalsh(norm@g@norm.swapaxes(1,2))
        require(eig.min()>0 and eig.max()<=1+rule["max_gram_error"],"nonphysical energy")
        return eig
    low=project(b)
    mock=project(r)
    scores=dict(angle_max=low[:,-1],angle_mean=low.mean(1),
                angle_volume=np.exp(np.log(low).mean(1)),angle_shape=low[:,-1]/low.mean(1),
                shuffled_max=mock[:,-1],shuffled_mean=mock.mean(1),
                energy_max=np.linalg.eigvalsh(contrast@b@contrast.T)[:,-1]/val.sum(1))
    return scores,low,ratio,err


def main():
    require(A["use_original_screen"] and A["screen"]=="screen","screen")
    items=ct.fill(inputs(A["screen"]),A["screen"],False)
    stats=[]
    for tag,a in items.items():
        g=ct.load("calibration") if tag=="calibration" else ct.load("screen",tag)
        values,angles,ratio,err=spectrum(g["gram"],g["projected"],g["shuffled"])
        a.update(values)
        use=keep(tag,a)
        stats.append(dict(tag=tag,n=use.sum(),min_ratio=ratio.min(),max_error=err.max(),
                          **{f"lambda_{i+1}":np.median(z[use]) for i,z in enumerate(angles.T)}))
    table("angles/geometry",stats)
    _,passes=screen(items,METHODS,"angles/screen")
    print("Pass criteria",passes[[A["primary"],*A["secondary"]]].to_dict(),
          "min eigenvalue ratio",min(v["min_ratio"] for v in stats),flush=True)


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
