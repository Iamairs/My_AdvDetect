"""Validate models and feature fits, then calibrate all scoring rules on normal data."""
import time
from base100 import (P, R, H, B, OUT, DEV, TARGETS, Source, setup, np, torch, check, hash_array, digest,
                     source, signature, cuts, write, read, paced, model_hash, orbit, save)
from orbit100 import Detector,Views


def code():
    return signature("orbit100.py","fit100.py")


def lock_hashes():
    return {ds:{name:digest(OUT/ds/name/"lock.json") for name in names} for ds,names in TARGETS.items()}


def load_normal(ds,name):
    folder = OUT/ds/name
    lock = read(folder/"lock.json")
    check(lock["code"]==code() and lock["weight"]==model_hash(ds,name),"locked detector")
    check(lock["feature_lock"]==digest(source.OUT/ds/name/"lock.json"),"normal statistics")
    check(digest(folder/"source.npz")==lock["sha"],"calibration")
    with np.load(folder/"source.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(cuts(f["values"],True),lock["cuts"])
    return lock


def frozen():
    path = OUT/"frozen.json"
    m = read(path)
    check(m["locks"]==lock_hashes() and m["code"]==code(),"frozen list")
    check(digest(OUT/"cifar10"/"training.json")==m["rgb"],"RGB field")
    return digest(path)


def reference(names,obs):
    result = {}
    for view,folder in (("scaled",orbit.OUT/"无网络消融"),("flow",orbit.OUT)):
        lock = read(folder/"lock.json")
        with np.load(folder/"source.npz",allow_pickle=False) as bundle:
            if view=="scaled":
                v,pred = bundle["values"],bundle["scaled_pred"]
            else:
                v,pred = bundle["cal17"],bundle["cal17_choices"]
        np.testing.assert_array_equal(obs[view+"_choices"],pred[:,1:])
        for k in H["lengths"]:
            prev = view+"_"+str(k) if view=="scaled" else "deviation_"+str(k)
            new = view+"_"+str(k)
            p = v[:,lock["methods"].index(prev)]
            q = obs["values"][:,names.index(new)]
            result[new]=dict(correlation=float(np.corrcoef(p,q)[0,1]),median_gap=float(np.median(abs(p-q))))
            check(result[new]["correlation"]>.999,"ResNet18 reference")
    return result


def calibrate(ds):
    src,views = Source(ds),Views(ds)
    train,_ = src.images("fit")
    calib,meta = src.images("cal17")
    train_hash,cal_hash = hash_array(train),hash_array(calib)
    del train
    if ds=="cifar10":
        stamp = read(OUT/ds/"training.json")
        check(stamp["source"]==src.identity and stamp["fit"]==train_hash,"source")
    with paced(src.pace):
        views.test(torch.from_numpy(calib[:R["sanity"]]).to(DEV))
    for name in TARGETS[ds]:
        dest = OUT/ds/name
        dest.mkdir(parents=True,exist_ok=True)
        if not (dest/"lock.json").exists():
            start,cur = time.perf_counter(),code()
            print("calibrate",ds,name,flush=True)
            net = Detector(src,name,views)
            check(net.lock["fit"]["pixels"]==train_hash and net.lock["cal_pixels"]==cal_hash,"normal data")
            names,r = net.run(calib)
            with np.load(net.path/"cal.npz",allow_pickle=False) as f:
                for key in ("ids","scene","label"):
                    np.testing.assert_array_equal(meta[key],f[key])
                np.testing.assert_array_equal(r["pred"],f["views"][:,0])
                old = f["values"][:,net.lock["link"]["names"].index("ordinary_md")]
                now = r["values"][:,names.index("ordinary_md")]/len(net.sd)
                np.testing.assert_allclose(now,old,rtol=.001,atol=.0001)
            k = R["sanity"]
            keys,solo = net.run(calib[:k],batch=1)
            check(names==keys,"single image")
            np.testing.assert_allclose(solo["values"],r["values"][:k],rtol=.002,atol=P["score"]["agreement_margin"])
            for key in ["pred","flow_choices","scaled_choices"]:
                np.testing.assert_array_equal(solo[key],r[key][:k])
            ref = reference(names,r) if ds=="mstar" and name=="resnet18" else {}
            stats = {}
            for mode in H["modes"]:
                keep = r[mode+"_choices"]==r["pred"][:,None]
                stats[mode] = dict(rms=float(np.median(r[mode+"_rms"])),clip=float(np.median(r[mode+"_clip"])),
                                   agreement=float(keep.mean()),all_agree=int(keep.all(1).sum()))
            np.savez_compressed(dest/"source.npz",**r,**meta)
            check(code()==cur,"code changed")
            write(dest/"lock.json",dict(code=cur,identity=src.identity,train=train_hash,calibration=cal_hash,
                 methods=names,cuts=cuts(r["values"],True).tolist(),weight=model_hash(ds,name),stats=stats,
                 sha=digest(dest/"source.npz"),speed=views.speed_sha,field=views.sha,reference=ref,
                 feature_lock=digest(net.path/"lock.json"),seconds=time.perf_counter()-start))
            del net
        rec = load_normal(ds,name)
        check(rec["identity"]==src.identity and rec["field"]==views.sha,"field/source")
        print(name,"normal agreement",[(m,round(rec["stats"][m]["agreement"],5))
               for m in H["modes"]],"s",round(rec["seconds"],1),flush=True)


if __name__=="__main__":
    setup()
    for dataset in TARGETS:
        calibrate(dataset)
    dest = OUT/"frozen.json"
    if not dest.exists():
        write(dest,dict(code=code(),locks=lock_hashes(),rgb=digest(OUT/"cifar10"/"training.json"),
              torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name()))
    print("all locked",frozen(),flush=True)
