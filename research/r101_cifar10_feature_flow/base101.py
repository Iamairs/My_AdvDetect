"""Normal CIFAR feature access and original MSTAR implementations, with no writes to prior runs."""
import csv
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT/P["output"]
DS, NAME, R, N, REF = (P[k] for k in ("dataset","receiver","runtime","normal","reference"))
sys.path[:0] = [str(HERE.parent/s) for s in ("r100_orbit_transfer","r088_cross_classifier","r086_local_flow")]
import common88 as origin
from common88 import (Source, torch, np, digest, read, write, check, hash_array, cuts, check_x, paced)
import sample88
import fit88
import evaluate88
import local86 as local
import common85 as cond
import common84 as orig
import fit84
import fit85
import score84
import score85
import contrasts86
import pack86
import shape85

DEV = R["device"]
OLD = origin.OUT/DS/NAME
FIT = OUT/"fit"
check(digest(origin.HERE/"protocol.yaml")==REF["protocol88"] and evaluate88.frozen()==REF["frozen88"],
      "r088 configuration or calibration")
check(DS=="cifar10" and NAME=="resnet18" and origin.model_hash(DS,NAME)==REF["weight"],"weights")
check(origin.S["alpha"]==P["alpha"] and P["conditions"]==origin.C["conditions"] and
      P["sources"]==list(origin.C["targets"]) and origin.C["epsilon_255"]==8,"conditions")
check(DEV==local.DEVICE==origin.DEVICE and R["thermal"]==origin.R["thermal"] and
      R["view_batch"]==origin.R["max_forward"] and R["images"]==origin.R["batch_cifar"],"runtime")
check(cond.W==orig.W==origin.C["targets"][NAME]["width"] and cond.K==origin.P[DS]["classes"],"features")
check(local.A["draws"]==origin.A["draws"] and local.A["noise_seed"]==origin.A["seed_draws"],"r086 draws")
check(orig.archive.P["md_ridge"]==origin.S["ridge"]==cond.F["control_ridge"],"ridge")


def code(*more):
    files = [HERE/f for f in ("base101.py","protocol.yaml",*more)]
    for module,names in [
        (orig.archive, ("common80.py","protocol.yaml")),
        (orig, ("protocol.yaml","common84.py","fit84.py","score84.py")),
        (cond, ("protocol.yaml","common85.py","fit85.py","score85.py","shape85.py","shape.yaml")),
        (local, ("protocol.yaml","local86.py","contrasts86.py","pack86.py","compact.yaml")),
        (origin, ("protocol.yaml","common88.py","sample88.py","fit88.py","evaluate88.py"))]:
        files.extend(module.HERE/n for n in names)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def save(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def checked(meta,folder):
    for key,sha in meta["files"].items():
        check(digest(folder/key)==sha,"file changed: "+key)


def normal_source():
    origin.setup()
    src = Source(DS)
    sampler,sha = sample88.get(src)
    prior = fit88.validate(src,NAME,sha)
    check(sha==REF["sampler"] and src.d.P["thermal"]["limit"]==R["thermal"],"sampler or pace")
    check(digest(OLD/"lock.json")==read(origin.OUT/"frozen.json")["locks"][DS][NAME],"prior lock")
    check(len(src.ids["fit"])==N["fit"] and len(src.ids["cal17"])==N["cal"] and
          len(src.ids["normal"])==N["test"],"CIFAR-10 split")
    return src,sampler,prior


def development(src):
    # Keep r088's 128-image sampler selection intact. r084 and r085 use the full official selection split.
    ids = np.sort(np.asarray(src.data["selection"].indices,dtype=np.int64))
    check(len(ids)==len(set(ids))==N["dev"] and set(src.ids["dev"])<=set(ids),"development")
    check(not (set(ids) & (set(src.ids["fit"])|set(src.ids["cal17"]))),"normal overlap")
    x = np.ascontiguousarray(src.train.data[ids].transpose(0,3,1,2),dtype=np.float32)/255.
    check_x(x,DS)
    return x,dict(ids=ids,scene=ids,label=np.asarray(src.train.targets)[ids])


class Encoder:
    """Record post-ReLU pooled endpoints and pre-ReLU pooled signed activations before in-place ReLU."""
    def __init__(self,src,sampler):
        self.src,self.sampler = src,sampler
        self.model = origin.classify(DS,NAME,src)
        block = self.model.backbone.layer4[1]
        check(isinstance(block.skip,torch.nn.Identity),"last skip")
        self.early,self.signed = [],[]
        block.register_forward_pre_hook(lambda _,x:self.early.append(x[0].mean((-1,-2))))
        block.relu.register_forward_pre_hook(lambda _,x:self.signed.append(x[0].mean((-1,-2))))

    def head(self):
        layer = self.model.backbone.fc
        return {k:v.detach().cpu().numpy() for k,v in layer.state_dict().items()}

    def forward(self,x):
        self.early.clear()
        self.signed.clear()
        logits,maps = self.model.forward_features(x)
        check(len(self.early)==1 and len(self.signed)==2 and len(maps)==4,"features")
        b = maps[-1].mean((-1,-2))
        check(b.shape==self.early[0].shape==(len(x),orig.W),"feature shape")
        return dict(early=self.early[0],deep=b,signed=self.signed[-1],z=logits)

    @torch.inference_mode()
    def extract(self,images,draws):
        check_x(images,DS)
        records = []
        for batch in torch.from_numpy(images).split(R["images"] if draws else R["view_batch"]):
            with paced(self.src.pace):
                x = batch.to(DEV)
                raw = torch.cat([x[:,None],self.sampler(x)],1) if draws else x[:,None]
                parts = [self.forward(v) for v in raw.flatten(0,1).split(R["view_batch"])]
                row = {k:torch.cat([p[k] for p in parts]).reshape(*raw.shape[:2],-1).cpu().numpy()
                       for k in parts[0]}
                if draws:
                    row["rms"] = (raw[:,1:]-x[:,None]).square().flatten(1).mean(1).sqrt().cpu().numpy()
                records.append(row)
        ans = {k:np.concatenate([p[k] for p in records]) for k in records[0]}
        check(all(np.isfinite(v).all() for v in ans.values()),"finite features")
        return ans


def first(pack):
    return {k:pack[k][:,0] if k in ("early","deep","signed","z") else pack[k] for k in pack}


def load_features():
    manifest = read(FIT/"features.json")
    check(manifest["code"]==code(),"encoder code changed")
    checked(manifest,FIT)
    return manifest


def prepare():
    if (FIT/"features.json").exists():
        return load_features()
    FIT.mkdir(parents=True,exist_ok=True)
    frozen = code()
    src,sampler,ref = normal_source()
    enc = Encoder(src,sampler)
    stat = {}
    files = []
    for tag in ("fit","dev","cal17"):
        x,meta = development(src) if tag=="dev" else src.images(tag)
        if tag=="dev":
            sampler.test(x)
        h = enc.extract(x,tag=="cal17")
        if tag=="fit":
            check(ref["fit"]["pixels"]==hash_array(x),"fit pixels")
            check(hash_array(h["deep"][:,0])==ref["fit"]["features"]["h"],"fit embedding")
        if tag=="cal17":
            check(ref["cal_pixels"]==hash_array(x),"calibration pixels")
            q = arrays(OLD/"cal.npz")
            np.testing.assert_array_equal(q["views"],h["z"].argmax(-1))
            np.testing.assert_allclose(q["rms"],h["rms"],rtol=1.e-6,atol=1.e-8)
        a,b = orig.endpoints(first(h))
        v = b-a
        predicted = h["z"][:,0].argmax(1)
        stat[tag] = dict(n=len(x),ids=hash_array(meta["ids"]),pixels=hash_array(x),
                         correct=int((predicted==meta["label"]).sum()),min_sd=[float(d.std(0).min())
                         for d in (a,b,v)],cosine=float(np.median((a*b).sum(1)/
                         np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1))))
        print(tag,stat[tag],flush=True)
        files.append(tag+".npz")
        np.savez(FIT/files[-1],**h,**meta)
    np.savez(FIT/"head.npz",**enc.head())
    check(code()==frozen,"encoder changed during extraction")
    write(FIT/"features.json",dict(code=frozen,split=src.identity,weight=REF["weight"],sampler=REF["sampler"],
          torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),stats=stat,
          files={k:digest(FIT/k) for k in [*files,"head.npz"]}))
    return load_features()


if __name__=="__main__":
    prepare()
    print("Normal feature lock",digest(FIT/"features.json"))
