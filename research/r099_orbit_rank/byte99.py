"""Eight-bit and class-switch sensitivity. Never alter any of the frozen readouts."""
import argparse
import time
from probe99 import OrbitProbe
from orbit99 import (np,torch,inputs,DEV,OUT,G,old,archive,normal,paced,load_scores,check,read,
                     write,digest,save,hash_array,HERE,calibrate,FIELDS)
from inputs91 import panels,summary_groups,indices,S,auc
from ablate99 import DEST

TARGET = DEST/"取整对照"
MODELS = ("flow","scaled")
NAMES = [k+"_"+str(n) for k in MODELS for n in (3,21)]


class Byte(OrbitProbe):
    def views(self,x):
        return (super().views(x)*255).round()/255

    @torch.inference_mode()
    def extract(self,images,pace):
        values,pred = [],[]
        for x in torch.from_numpy(images).split(5):
            with paced(pace):
                r = self((x.to(DEV)*255).round()/255)
                c = self.center[r["all_pred"][:,[0,1,-1]]]
                # Compute the 3-point statistic with exactly the same head and normal statistics.
                # Re-use the embedding captured by the classifier's final pooling hook.
                h = self.pooled.view(len(x),G,-1)[:,[0,1,-1]]
                d = ((h-h[:,:1])/self.scale+c[:,:1]-c) @ self.factor
                values.append(torch.stack((d.mean(1).square().sum(1),r["score"]),1).cpu().numpy())
                pred.append(r["all_pred"].cpu().numpy())
        return np.concatenate(values),np.concatenate(pred)

    def capture(self,layer,inp,out):
        self.parts.append(out)

    @property
    def pooled(self):
        h = torch.cat(self.parts)
        self.parts.clear()
        return h


def signature():
    return {name:digest(HERE/name) for name in ("probe99.py","byte99.py","orbit99.py","ablate99.py")}


def extract(calibration):
    TARGET.mkdir(exist_ok=True)
    mark = TARGET/("source.json" if calibration else "evaluation.json")
    check(not mark.exists(),"recorded")
    d,models = old.reader(),[Byte(k,G) for k in MODELS]
    for m in models:
        m.parts = []
        m.model.backbone.avgpool.register_forward_hook(m.capture)
    pace = d.Pace()
    if calibration:
        x,record = normal(d,"cal17",archive.inventory())
        obs = [(m.extract(x,pace)) for m in models]
        values = np.column_stack([o[0] for o in obs])
        for _,y in obs:
            np.testing.assert_array_equal(y[:,0],record["pred"])
        np.savez_compressed(TARGET/"source.npz",values=values)
        write(mark,dict(methods=NAMES,code=signature(),sha=digest(TARGET/"source.npz"),
                        cuts=calibrate(values).tolist()))
        print("calibrated",len(x))
        return
    stamp = read(TARGET/"source.json")
    check(stamp["code"]==signature() and stamp["sha"]==digest(TARGET/"source.npz"),"locked")
    with np.load(TARGET/"source.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["values"]),stamp["cuts"])
    parent,bank = load_scores(OUT)
    groups = {}
    for tag,x,record in inputs.evaluation_inputs(d):
        file = TARGET/(tag+".npz")
        recordfile = file.with_suffix(".meta.json")
        ident = dict(source=digest(TARGET/"source.json"),pixels=hash_array(x))
        if recordfile.exists():
            r = read(recordfile)
            check(r["identity"]==ident and r["sha"]==digest(file),tag)
            groups[tag]=r
            continue
        start = time.monotonic()
        obs = [m.extract(x,pace) for m in models]
        values = np.column_stack([o[0] for o in obs])
        for _,pred in obs:
            np.testing.assert_array_equal(pred[:,0],bank[tag]["byte_pred"])
        np.testing.assert_allclose(values[:,1],bank[tag]["values"][:,parent["methods"].index("byte_distance")],
                                   rtol=.001,atol=.0003)
        np.savez_compressed(file,values=values,flow=obs[0][1],scaled=obs[1][1],
                            **{k:record[k] for k in FIELDS})
        groups[tag] = dict(identity=ident,sha=digest(file),seconds=time.monotonic()-start)
        write(recordfile,groups[tag])
        print(tag,len(x),round(groups[tag]["seconds"],2))
    write(mark,dict(source=digest(TARGET/"source.json"),groups=groups))


def explain():
    a,b = load_scores(OUT),load_scores(DEST)
    reg = read(TARGET/"evaluation.json")
    check(reg["source"]==digest(TARGET/"source.json"),"source")
    other = {}
    for tag,r in reg["groups"].items():
        path = TARGET/(tag+".npz")
        check(r["sha"]==digest(path),"identity")
        with np.load(path,allow_pickle=False) as f:
            other[tag]=dict(f)
    full,stats = [],[]
    for j,key in enumerate(NAMES):
        mode,n = key.split("_")
        par,data = a if mode=="flow" else b
        k = par["methods"].index("deviation_"+n if mode=="flow" else key)
        original = data["normal"]["values"][:,k]
        rounded = other["normal"]["values"][:,j]
        at = indices(original[:,None],S["alpha"])[0]
        bt = indices(rounded[:,None],S["alpha"])[0]
        fixed = read(TARGET/"source.json")["cuts"][j]
        for tag,r in data.items():
            for field in FIELDS:
                np.testing.assert_array_equal(r[field],other[tag][field])
            y = r["choices" if mode=="flow" else "scaled_pred"]
            if n=="3":
                y = y[:,[0,1,-1]]
            v,u = r["values"][:,k],other[tag]["values"][:,j]
            remains = other[tag][mode][:,0]!=r["label"]
            keep = (y==y[:,:1]).all(1)
            wrong = (y!=r["label"][:,None]).all(1)
            full.append(dict(method=key,group=tag,n=len(v),common=remains.sum(),
                       a_hits=(v>at).sum(),b_hits=(u>bt).sum(),fixed_byte=(u>fixed).sum(),
                       a_common=((v>at)&remains).sum(),b_common=((u>bt)&remains).sum(),
                       same=keep.sum(),same_hits=((v>at)&keep).sum(),always_wrong=wrong.sum(),
                       detected_wrong=((v>at)&wrong).sum()))
        for src,cond,attacks in summary_groups():
            tags = [g for s,t,g in panels() if s==src and t in attacks]
            rows = [r for r in full if r["method"]==key and r["group"] in tags]
            rec = dict(method=key,source=src,conditions=cond)
            for m in ("n","common","a_hits","b_hits","same","same_hits","always_wrong","detected_wrong"):
                rec[m] = sum(r[m] for r in rows)
            for m in ("a","b"):
                rec[m] = np.mean([r[m+"_hits"]/r["n"] for r in rows])
                rec[m+"_common"] = np.mean([r[m+"_common"]/r["common"] for r in rows])
            stats.append(rec)
            if cond=="eight":
                print(key,*[round(float(rec[q])*100,3) for q in ("a","b","a_common","b_common")],
                      rec["same_hits"],rec["same"],rec["detected_wrong"],rec["always_wrong"])
    save(TARGET/"groups.csv",full)
    save(TARGET/"summary.csv",stats)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["source","test","report"])
    action = p.parse_args().stage
    if action=="report":
        explain()
    else:
        extract(action=="source")
