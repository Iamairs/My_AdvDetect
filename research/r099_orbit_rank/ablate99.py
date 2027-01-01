"""Remove the learned coordinates, leaving fixed phase assignments and readouts untouched."""
import argparse
import time
import yaml
from orbit99 import (P, G, HERE, OUT, ROOT, DEV, Orbit, measures, np, torch, signature, read, write,
                     old, archive, normal, check, digest, hash_array, inputs, calibrate, load_scores,
                     FIELDS, paced, validate)
from run99 import frozen

Q = yaml.safe_load((HERE/"ablation.yaml").read_text(encoding="utf-8"))
DEST = ROOT/Q["output"]
check(digest(OUT/"lock.json")==Q["parent"],"parent")
PARENT = ["one","deviation_3","deviation_21","raw_deviation"]


def code():
    return {**signature(),**{k:digest(HERE/k) for k in ("ablate99.py","ablation.yaml")}}


class NoNetwork(Orbit):
    @torch.inference_mode()
    def batch(self,x):
        field = self.field
        fixed = field.decompose(x)
        d = fixed[:,12:]
        other = fixed[:,:12]
        mu,sd = field.mu[:,12:],field.sd[:,12:]
        n,m = len(x),G-1
        scores,diagnostics = {},{}
        for tag in ("direct","scaled"):
            basis = d if tag=="scaled" else d*sd+mu
            v = self.move(basis,torch.arange(1,G,device=DEV)).flatten(0,1)
            if tag=="direct":
                v = (v-mu)/sd
            retained = other[:,None].expand(-1,m,-1,-1,-1).flatten(0,1)
            moved = field.compose(torch.cat((retained,v),1)).view(n,m,128,128).clamp(0,1)
            obs = self.encode_path(torch.cat((x,moved),1))
            for label,key in (("","within"),("_uncentered","raw")):
                prefix = tag+label
                h = obs[key]
                scores[prefix+"_1"] = h[:,1].square().sum(1)
                scores[prefix+"_3"] = measures(h[:,[0,1,-1]])[1]
                scores[prefix+"_21"] = measures(h)[1]
            diagnostics[tag+"_rms"] = (moved-x).square().mean((1,2,3)).sqrt()*255
            diagnostics[tag+"_pred"] = obs["pred"]
        diagnostics["values"] = torch.stack(list(scores.values()),1)
        diagnostics["choices"] = diagnostics["direct_pred"]
        return list(scores),{k:v.cpu().numpy() for k,v in diagnostics.items()}

    def run(self,images,pace):
        validate(images)
        rows = []
        for x in torch.from_numpy(images).split(Q["batch"]):
            with paced(pace):
                names,row = self.batch(x.to(DEV))
                rows.append(row)
        result = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.testing.assert_array_equal(result["choices"][:,0],result["scaled_pred"][:,0])
        check(np.isfinite(result["values"]).all(),"measure")
        return names,result


def source():
    check(not (DEST/"lock.json").exists(),"locked")
    DEST.mkdir(exist_ok=True)
    stamp = code()
    frozen()
    model,d = NoNetwork(),old.reader()
    x,meta = normal(d,"cal17",archive.inventory())
    pace = d.Pace()
    names,res = model.run(x,pace)
    np.testing.assert_array_equal(res["choices"][:,0],meta["pred"])
    rms = []
    for b in torch.from_numpy(x).split(Q["batch"]):
        with torch.no_grad(),paced(pace):
            y = b.to(DEV)
            moved = model.path_views(y)[:,1:]
            rms.append(((moved-y).square().mean((1,2,3)).sqrt()*255).cpu().numpy())
    res["flow_rms"] = np.concatenate(rms)
    np.savez_compressed(DEST/"source.npz",**res)
    check(code()==stamp,"code")
    write(DEST/"lock.json",dict(code=stamp,sha=digest(DEST/"source.npz"),methods=names,
          cuts=calibrate(res["values"]).tolist(),weight=archive.P["weight_sha"],parent=Q["parent"]))
    print("normal medians",[(k,float(np.median(res[k]))) for k in ("flow_rms","direct_rms","scaled_rms")])


def check_source():
    lock = read(DEST/"lock.json")
    check(code()==lock["code"] and digest(DEST/"source.npz")==lock["sha"],"ablation inputs")
    with np.load(DEST/"source.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(calibrate(data["values"]),lock["cuts"])
    return lock


def evaluate():
    check(not (DEST/"evaluation.json").exists(), "already evaluated")
    lock = check_source()
    link = dict(lock=digest(DEST/"lock.json"), reference=P["reference"])
    folder = DEST/"scores"
    folder.mkdir(exist_ok=True)
    net, d = NoNetwork(), old.reader()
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
    write(DEST/"evaluation.json", dict(**link, groups=groups))


def report():
    from report91 import tabulate,paired_intervals
    check_source()
    lap,extra = load_scores(DEST)
    par,data = load_scores(OUT)
    order = [par["methods"].index(k) for k in PARENT]
    cross = dict(methods=lap["methods"]+PARENT,cuts=lap["cuts"]+[par["cuts"][j] for j in order])
    for tag,p in extra.items():
        for k in FIELDS:
            np.testing.assert_array_equal(p[k],data[tag][k])
        p["values"] = np.column_stack([p["values"],data[tag]["values"][:,order]])
    tabulate(DEST,cross,extra)
    paired_intervals(DEST,cross,extra,Q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = {"calibrate":source,"evaluate":evaluate,"report":report}
    p.add_argument("action",choices=modes)
    modes[p.parse_args().action]()
