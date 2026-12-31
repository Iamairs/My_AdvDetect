"""Only 17° normals set the line. All trained modules are reused unchanged."""
import shutil
from local86 import (P, OUT, HERE, prev, base, prior, np, torch, C, A, SCORES, Detector,
                     read, write, check, digest, signature, calibrate)
from score85 import SCORES as OLD


def verified():
    rec=read(OUT/"lock.json")
    check(rec["signature"]==signature() and rec["methods"]==SCORES and
          digest(OUT/"cal17.npz")==rec["calibration"],"calibration changed")
    with np.load(OUT/"cal17.npz",allow_pickle=False) as f:
        cuts=calibrate(f["values"])
    np.testing.assert_array_equal(cuts,rec["cuts"])
    return cuts


def crosscheck(data, ref, pred):
    np.testing.assert_array_equal(data["views"][:,0],pred)
    errors={}
    for name in ("transport","hidden","unweighted","md_signed"):
        now=data["values"][:,SCORES.index(name)]
        before=ref[:,OLD.index("marginal" if name=="hidden" else name)]
        np.testing.assert_allclose(now,before,rtol=C["score_tol"],atol=1.e-7)
        errors[name]=float(np.max(abs(now-before)/before))
    return errors


def main():
    if (OUT/"lock.json").exists():
        print(verified())
        return
    m=Detector()
    d=prior.source_data()
    x=d.clean("cal17")
    groups,_,_=base.normal_sets()
    orig=groups["cal17"]
    np.testing.assert_array_equal(orig["scene"],[r["parent_scene"] for r in d.records()["cal17"]])
    np.testing.assert_array_equal(orig["label"],d.labels("cal17"))
    idx=prior.split(d)
    for k in ("fit","dev"):
        check(not set(orig["scene"]).intersection(groups[k]["scene"][idx[k]]),k)
    obs=m.run(x,d.Pace())
    with np.load(prev.OUT/"source.npz",allow_pickle=False) as f:
        err=crosscheck(obs,f["cal17_values"],orig["pred"])
    cuts=calibrate(obs["values"])
    fp=(obs["values"]>cuts).sum(0)
    check(len(x)==409 and (fp==19).all(),"calibration")
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"cal17.npz",**obs,scene=orig["scene"],label=orig["label"])
    shutil.copyfile(HERE/"protocol.yaml",OUT/"protocol.yaml")
    write(OUT/"lock.json",dict(signature=signature(),methods=SCORES,cuts=cuts.tolist(),
          calibration=digest(OUT/"cal17.npz"),hits=fp.tolist(),error=err,
          torch=str(torch.__version__),device=torch.cuda.get_device_name(),base=P["base"]))
    for j,name in enumerate(SCORES):
        print(name,"median",round(float(np.median(obs["values"][:,j])),5),"cut",round(cuts[j],5))
    print("max relative errors",err)
    verified()


if __name__=="__main__":
    main()
