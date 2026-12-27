"""Same images and frozen detectors. Lower the larger of two measured RMS values for diagnosis."""
from pathlib import Path

import numpy as np
import torch
import yaml

from model061 import S
from diagnostic061 import read_slice, table, REPORT, KEY, threshold
from base061 import source, read, write, hash_array, digest, check, validate, HERE
from split061 import native, partition, group
from evaluate061 import TEST
from train061 import restore, key, all_models
from pairs061 import rms

C = yaml.safe_load((HERE/"recheck.yaml").read_text(encoding="utf-8"))


@torch.inference_mode()
def replay(x, args):
    net = restore(args,"cpu")
    validate(x)
    return np.concatenate([net(v).numpy() for v in torch.from_numpy(x).split(C["cpu_batch"])])


def scale_down(a,x,target):
    change=a.astype(float)-x
    factor=target/rms(change)
    check(np.all((0<factor)&(factor<=1.0)),"only interpolation")
    y=(x+change*factor[:,None,None,None]).astype("f")
    np.testing.assert_allclose(rms(y.astype(float)-x),target,atol=C["energy_atol"],rtol=0)
    return y


def main():
    torch.set_num_threads(C["replay_cpu_threads"])
    r=read_slice(["normal",S["fit"],"transfer"])
    eligible = r[S["fit"]]["used"]&r["transfer"]["used"]
    d=source()
    raw=d.clean("normal")
    scenes=partition(d)["check"]
    x,y,a,_=native(d,raw,scenes)
    z,_=group(d,raw,"transfer",scenes)
    for tag,images in [("normal",x),(S["fit"],y),("transfer",z)]:
        check(hash_array(images)==read(TEST/(tag+".json"))["pixels"],"images")
        np.testing.assert_array_equal(r[tag]["ids"],a["ids"])
    x,y,z=x[eligible],y[eligible],z[eligible]
    direct=rms(y.astype(float)-x)
    transfer=rms(z.astype(float)-x)
    minimum=np.minimum(direct,transfer)
    lighter=scale_down(y,x,minimum)
    other=scale_down(z,x,minimum)
    combined=np.concatenate([y,z,lighter,other])
    rows=[]
    comparisons=[]
    errors=[]
    for args in all_models():
        detector=key(*args)
        full=r[S["fit"]][detector][eligible]
        alt=r["transfer"][detector][eligible]
        th=threshold(r["normal"][detector],"equal_fpr")
        orig,cross,s,t=np.split(replay(combined,args),4)
        for v,u in [(full,orig),(alt,cross)]:
            np.testing.assert_allclose(v,u,atol=C["absolute_tolerance"],rtol=C["max_relative_difference"])
            errors.append(float(abs(v-u).max()))
        for rel in C["near_rms_relative"]:
            take=np.maximum(direct,transfer)<=minimum*(1+rel)
            rows.append(dict(detector=detector,rel=rel,n=int(take.sum()),
                             higher=int((full[take]>alt[take]).sum()),
                             direct=int((full[take]>th).sum()),transfer=int((alt[take]>th).sum())))
        comparisons.append(dict(detector=detector,n=len(s),higher=int((s>t).sum()),
                          direct=int((s>th).sum()),transfer=int((t>th).sum()),
                          same_base_gap_median=np.median(s-t)))
    f=table("similar_rms",rows)
    g=table("equalized_rms",comparisons)
    write(REPORT/"strength.json",dict(source=digest(Path(__file__)), config=digest(HERE/"recheck.yaml"),
          ids=a["ids"][eligible].tolist(),input_hash=hash_array(combined),
          max_absolute_replay_error=max(errors),maximum_rms_error=float(
              abs(rms(lighter.astype(float)-x)-rms(other.astype(float)-x)).max()),
          greater_in_transfer=int((transfer>=direct).sum())))
    print(f[f.detector.str.startswith(KEY)].to_string(index=False))
    print(g.to_string(index=False),"max error",max(errors))


if __name__=="__main__":
    main()
