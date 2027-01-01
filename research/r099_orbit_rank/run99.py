"""Fit no network. Calibrate on normal images. Assess a fixed rule and a calibrated rule."""
import argparse
import time

from orbit99 import (P,G,OUT,DEV,torch,np,inputs,read,write,check,digest,old,archive,normal,
                     signature,calibrate,load_scores,FIELDS,save,hash_array,Orbit)


def calibrate_source():
    check(not (OUT/"lock.json").exists(),"locked")
    OUT.mkdir(parents=True,exist_ok=True)
    code = signature()
    d,net = old.reader(),Orbit()
    inv,pace,source = archive.inventory(),d.Pace(),{}
    visited = set(normal(d,"fit",inv)[1]["scene"])
    stats = {}
    for tag in ("dev","cal17"):
        x,meta = normal(d,tag,inv)
        check(not visited & set(meta["scene"]),tag)
        visited.update(meta["scene"])
        if tag == "dev":
            with inputs.paced(pace):
                tests = net.consistency(torch.from_numpy(x[:P["batch"]]).to(DEV))
            print(tests)
        names,obs = net.run(x,pace)
        pred = obs["choices"]
        values = obs["values"]
        np.testing.assert_array_equal(pred[:,0],meta["pred"])
        keep = pred[:,1:] == pred[:,:1]
        top = values[:,names.index("ratio_21")] > 1.
        stats[tag] = dict(agreement=float(keep.mean()),always=int(keep.all(1).sum()),n=len(x),
                          raw_rule=int(top.sum()),byte_rule=int((values[:,names.index("byte_ratio")]>1).sum()))
        print(tag,stats[tag])
        if tag == "dev":
            check(keep.mean() >= P["min_agree"],"normal agreement")
            keys,solo = net.run(x[:4],pace,batch=1)
            check(keys == names,"methods")
            np.testing.assert_allclose(values[:4],solo["values"],rtol=.002,atol=.0005)
            np.testing.assert_array_equal(pred[:4],solo["choices"])
        source[tag] = values
        source[tag+"_choices"] = pred
        source[tag+"_distances"] = obs["distances"]
    np.savez_compressed(OUT/"source.npz",**source)
    check(signature() == code,"code changed")
    write(OUT/"lock.json",dict(files={"source.npz":digest(OUT/"source.npz")},code=code,methods=names,
          stats=stats,cuts=calibrate(source["cal17"]).tolist(),tests=tests,weight=archive.P["weight_sha"],
          torch=str(torch.__version__),device=torch.cuda.get_device_name()))


def frozen():
    lock = read(OUT/"lock.json")
    check(lock["code"] == signature(),"signature")
    for k,v in lock["files"].items():
        check(digest(OUT/k)==v,k)
    with np.load(OUT/"source.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["cal17"]),lock["cuts"])
    return lock


def evaluate():
    check(not (OUT/"evaluation.json").exists(), "already evaluated")
    lock = frozen()
    link = dict(lock=digest(OUT/"lock.json"), reference=P["reference"])
    folder = OUT/"scores"
    folder.mkdir(exist_ok=True)
    net, d = Orbit(), old.reader()
    pace, groups = d.Pace(), {}
    for tag, x, meta in inputs.evaluation_inputs(d):
        file = folder/(tag+".npz")
        path = file.with_suffix(".json")
        identity = dict(**link, pixels=hash_array(x))
        if path.is_file():
            prev = read(path)
            check(identity == prev["identity"] and digest(file) == prev["sha"], tag)
            groups[tag] = prev
            continue
        start = time.monotonic()
        names, obs = net.run(x, pace)
        check(names == lock["methods"], tag)
        np.testing.assert_array_equal(obs["choices"][:, 0], meta["pred"])
        elapsed = time.monotonic() - start
        np.savez_compressed(file, **obs, **{k: meta[k] for k in FIELDS})
        groups[tag] = dict(identity=identity, sha=digest(file), n=len(x), seconds=elapsed)
        write(path, groups[tag])
        print(tag, len(x), round(elapsed, 2))
    write(OUT/"evaluation.json", dict(**link, groups=groups))


def report():
    from report91 import report as assess
    from inputs91 import indices,S
    lock,data = load_scores(OUT)
    cuts = indices(data["normal"]["values"],S["alpha"])
    rows = []
    for tag,r in data.items():
        keep = (r["choices"] == r["pred"][:,None]).all(1)
        wrong = (r["choices"] != r["label"][:,None]).all(1)
        for key in ("ratio_21","raw_ratio","byte_ratio","common_ratio","deviation_21","raw_deviation"):
            j = lock["methods"].index(key)
            v = r["values"][:,j]
            hits = v > cuts[j]
            rows.append(dict(group=tag,method=key,n=len(v),same=keep.sum(),hits=(hits & keep).sum(),
                             never_correct=wrong.sum(),still_wrong_hits=(hits & wrong).sum(),
                             uncalibrated=int((v>1).sum()) if "ratio" in key else ""))
    save(OUT/"agreement.csv",rows)
    assess(OUT,P)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choices = {"calibrate":calibrate_source,"evaluate":evaluate,"report":report}
    parser.add_argument("step",choices=choices)
    choices[parser.parse_args().step]()
