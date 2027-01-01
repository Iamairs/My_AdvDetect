"""Cross the two previously locked transformations with the same previously locked readouts."""
import argparse
import time
import yaml

from field98 import (HERE, ROOT, OUT, N, DEV, torch, np, FIELDS, archive, inputs, old, normal, paced,
                     check, digest, read, write, load_scores, calibrate, save, signature)
from score98 import Detector
from run98 import frozen as parent

Q = yaml.safe_load((HERE/"ablation.yaml").read_text(encoding="utf-8"))
DEST = ROOT/Q["output"]
check(digest(OUT/"lock.json")==Q["parent"],"r098 identity")


def files():
    return {**signature(True),**{k:digest(HERE/k) for k in ("ablation.yaml","ablate98.py")}}


class Replay(Detector):
    def __init__(self):
        self.spec,par = parent()
        super().__init__(par)

    def components(self,step,pred,key,out):
        centers = self.stat["deep_means"][pred]
        diff = (centers[:,:1]-centers[:,1:]) @ self.stat["deep_factor"]
        for suffix,x in (("",step),("_class",step+diff)):
            for name,y in (("single",x[:,N-1]),("end",x[:,[N-1,2*N-1]].mean(1)),("full",x.mean(1))):
                out[key+"_"+name+suffix] = y.square().sum(1)
        a,b = step[:,N-1],step[:,2*N-1]
        return torch.nn.functional.cosine_similarity(a,b,dim=-1)

    def angles(self,x):
        a = self.start(x)
        return torch.cat((x,self.views(a,self.spec["angle"]),
                          self.views(a,self.spec["raw_angle"],"raw")),1).clamp(0,1)

    @torch.inference_mode()
    def batch(self,x):
        scores,diagnostics = {},{}
        for as_byte in (False,True):
            if as_byte:
                images = (self.angles((x*255).round()/255)*255).round()/255
            else:
                images = self.angles(x)
            # Compare mean feature vs. feature of mean of exactly the same clipped views.
            # The residual would be identically zero for an affine feature map.
            if not as_byte:
                mids = torch.stack([.5*(images[:,N+j]+images[:,2*N+j]) for j in (0,2*N)],1)
                images = torch.cat((images,mids),1)
            h,_,pred = self.measure(images)
            delta = self.whiten(h)
            if not as_byte:
                for i,k in enumerate(("flow","raw")):
                    mu = delta[:,[N-1+2*i*N,2*N-1+2*i*N]].mean(1)
                    midpoint = delta[:,4*N+i]
                    scores[k+"_mean_image"] = midpoint.square().sum(1)
                    scores[k+"_nonlinear"] = (mu-midpoint).square().sum(1)
                    diagnostics[k+"_mean_norm"] = delta[:,[N-1+2*i*N,2*N-1+2*i*N]].square().sum(2).mean(1)
                pred = pred[:,:1+4*N]
            for i,mode in enumerate(("flow","raw")):
                u,v = 2*N*i,2*N*(i+1)
                k = ("byte_" if as_byte else "")+mode
                labels = torch.cat((pred[:,:1],pred[:,1+u:1+v]),1)
                diagnostics[k+"_cos"] = self.components(delta[:,u:v],labels,k,scores)
            diagnostics["byte_choices" if as_byte else "choices"] = pred
        diagnostics["values"] = torch.stack(list(scores.values()),1)
        return list(scores),{k:v.cpu().numpy() for k,v in diagnostics.items()}

    def replay(self,x,pace):
        packs = []
        for block in torch.from_numpy(x).split(Q["batch"]):
            with paced(pace):
                names,record = self.batch(block.to(DEV))
                packs.append(record)
        return names,{k:np.concatenate([r[k] for r in packs]) for k in packs[0]}


def verify(names,result,values,choices,methods):
    np.testing.assert_array_equal(result["choices"],choices[:,:1+4*N])
    repeated = dict(flow_full="mean_4",raw_full="raw_rotation",flow_single="positive_4",
                    flow_end="end_4",flow_end_class="end_center",flow_full_class="variable_center")
    for new,old_name in repeated.items():
        a,b = result["values"][:,names.index(new)],values[:,methods.index(old_name)]
        np.testing.assert_allclose(a,b,rtol=.001,atol=.0002,err_msg=new)
    check(np.isfinite(result["values"]).all(),"finite replay")


def source():
    check(not (DEST/"lock.json").exists(),"locked")
    DEST.mkdir(parents=True,exist_ok=True)
    code = files()
    d,engine = old.reader(),Replay()
    inv,pace = archive.inventory(),d.Pace()
    x,meta = normal(d,"cal17",inv)
    names,res = engine.replay(x,pace)
    with np.load(OUT/"source.npz",allow_pickle=False) as f:
        verify(names,res,f["cal17"],f["cal17_choices"],engine.spec["methods"])
    np.testing.assert_array_equal(meta["pred"],res["choices"][:,0])
    np.savez_compressed(DEST/"source.npz",**res)
    check(files()==code,"source")
    write(DEST/"lock.json",dict(code=code,parent=Q["parent"],weight=engine.spec["weight"],
          sha=digest(DEST/"source.npz"),methods=names,cuts=calibrate(res["values"]).tolist()))
    print(len(x),"normal calibration, six parent columns verified")


def test():
    check(not (DEST/"evaluation.json").exists(),"evaluated")
    lock = read(DEST/"lock.json")
    check(files()==lock["code"] and digest(DEST/"source.npz")==lock["sha"],"ablation identity")
    d,engine = old.reader(),Replay()
    keys,data = load_scores(OUT)
    folder = DEST/"scores"
    folder.mkdir(exist_ok=True)
    anchor = digest(DEST/"lock.json")
    packs,pace = {},d.Pace()
    for tag,x,meta in inputs.evaluation_inputs(d):
        path = folder/(tag+".npz")
        stamp = path.with_suffix(".json")
        for k in FIELDS:
            np.testing.assert_array_equal(meta[k],data[tag][k])
        if stamp.exists():
            record = read(stamp)
            check(anchor==record["lock"] and digest(path)==record["sha"],tag)
            packs[tag]=record
            continue
        start = time.monotonic()
        names,res = engine.replay(x,pace)
        check(names==lock["methods"],"names")
        verify(names,res,data[tag]["values"],data[tag]["choices"],keys["methods"])
        np.savez_compressed(path,**res,**{k:meta[k] for k in FIELDS})
        packs[tag]=dict(sha=digest(path),lock=anchor,n=len(x),seconds=time.monotonic()-start)
        write(stamp,packs[tag])
        print(tag,len(x),round(packs[tag]["seconds"],1))
    write(DEST/"evaluation.json",dict(lock=anchor,groups=packs,prior=digest(OUT/"evaluation.json")))


def report():
    from report91 import report as assess
    assess(DEST,Q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = {"calibrate":source,"evaluate":test,"report":report}
    p.add_argument("action",choices=modes)
    modes[p.parse_args().action]()
