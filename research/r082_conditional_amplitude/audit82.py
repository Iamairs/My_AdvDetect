"""Independent checks of sample identity, forward pass, losses, score conventions and ROC."""
import csv

from model82 import np, archive, HERE, P, OUT, S, check, digest, read, write, locked
from pixel82 import (DEST, C, Pixel, torch, setup)
from report82 import collect, panels, summary_groups
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.special import log_softmax


def table(name):
    with (OUT/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def by_archive(packs):
    for source, tag, key in panels():
        if source == P["model"]:
            continue
        path = archive.ARCHIVE/"shift"/source/(tag+".npz")
        meta = read(path.with_suffix(".json"))
        check(meta["sha256"]==digest(path) and meta["name"]==source and meta["tag"]==tag, key)
        with np.load(path, allow_pickle=False) as a:
            for k in ("ids","label","scene"):
                np.testing.assert_array_equal(a[k][a["valid"]], packs[key][k])
            np.testing.assert_array_equal(a["z"][a["valid"]].argmax(1), packs[key]["pred"])


def check_reports(names, cuts, packs):
    normal = packs["normal"]["values"]
    with np.load(OUT/"source_scores.npz") as lin, np.load(DEST/"source.npz") as pix:
        cv = np.c_[lin["cal17"],pix["cal17"]]
    np.testing.assert_array_equal(np.partition(cv, 389, axis=0)[389],cuts)
    n = len(normal)
    rows = table("metrics.csv")
    check(len(rows)==len(names)*len(panels()), "metrics size")
    actual = {}
    for r in rows:
        j = names.index(r["method"])
        source, tag = r["source"], r["attack"]
        key = tag if source == P["model"] else source+"__"+tag
        x = normal[:,j]
        y = packs[key]["values"][:,j]
        truth, vals = np.r_[np.zeros(n), np.ones(len(y))], np.r_[x,y]
        auc = roc_auc_score(truth,vals)
        fp,tp,_=roc_curve(truth,vals,drop_intermediate=False)
        tpr = tp[fp<=S["alpha"]].max()
        np.testing.assert_allclose([auc,tpr],[float(r["auroc"]),float(r["tpr5"])],atol=1e-12)
        for val, name in [(x,"fp"),(y,"tp")]:
            check(int(r[name+"5"])==sum(val>float(r["cut5"])), "roc")
            check(int(r["fixed_"+name])==sum(val>cuts[j]), "fixed")
            if "difference" in names[j]:
                if name == "tp":
                    check(sum(val>0)==int(r["zero_tp"]), "zero count")
                np.testing.assert_allclose(np.mean(val>0), float(r["zero_"+name+"r"]), atol=1e-12)
        check(int(r["n"]) == len(y) and int(r["n_clean"]) == n and int(r["fp5"])<=40, key)
        actual[names[j],source,tag] = np.array([auc,tpr,np.mean(y>cuts[j]),len(y)])
    group_keys = {(s,g):tags for s,g,tags in summary_groups()}
    totals = table("summary.csv")
    check(len(totals)==len(names)*len(group_keys), "summary size")
    for r in totals:
        tags = group_keys[r["source"],r["conditions"]]
        a = np.array([actual[r["method"],r["source"],tag] for tag in tags])
        check(sum(a[:,3])==int(r["n"]), "summary n")
        np.testing.assert_allclose(a[:,:3].mean(0),[float(r[k])for k in ("auroc","tpr5","fixed_tpr")])
    for r in table("intervals.csv"):
        tags = group_keys[r["source"],r["conditions"]]
        def mean(name):
            return np.mean([actual[name,r["source"],t][1]for t in tags]) if name else 0.
        np.testing.assert_allclose(mean(r["measured"])-mean(r["subtract"]),float(r["tpr5"]),atol=1e-12)
    return len(rows),len(totals)


@torch.inference_mode()
def check_losses(par,packs):
    """Double-precision replay, first and last sample per condition."""
    net = Pixel()
    net.load_state_dict(torch.load(DEST/"best.pt", map_location="cpu", weights_only=True))
    net.eval().double()
    rms = read(DEST/"lock.json")["rms"]
    maxerr = 0.
    for key, rec in packs.items():
        with np.load(OUT/"scores"/(key+".npz"), allow_pickle=False) as stored:
            b, x = (stored[f][[0,-1]].astype(float) for f in ("blocks","signed"))
        z = ((x-par["mu"])/par["sd"])@par["chol"]
        z = z/np.linalg.norm(z,axis=1,keepdims=True)-par["offset"]
        y = (b-par["center"])/par["scale"]
        e0 = y@par["past"]
        dz = z@par["feature"]
        linear = (dz*(2*e0+dz)).sum(1)
        delta = (x-par["mu"])/par["sd"] - par["means"][rec["pred"][[0,-1]]]
        md = np.square(delta@par["chol"]).sum(1)
        np.testing.assert_allclose(linear,rec["values"][[0,-1],0],atol=1e-10)
        np.testing.assert_allclose(md,rec["values"][[0,-1],3],atol=1e-8)
        bins = C["bins"]
        obs = np.minimum(np.floor(b*bins).astype(np.int64), bins-1).reshape(-1,24,24)
        def losses(cond):
            logits = net(torch.from_numpy(obs),torch.from_numpy(cond/rms)).numpy()
            logp = log_softmax(logits, axis=1)
            nll = -np.take_along_axis(logp,obs[:,None],axis=1).mean((1,2,3))
            amp = np.einsum("ncij,c->nij",np.exp(logp),(np.arange(bins)+.5)/bins)
            return nll,((amp.reshape(b.shape)-b)**2).mean(1)
        ga,gm = losses(z)
        na,nm = losses(np.zeros_like(z))
        ref = np.c_[ga-na,ga,na,gm-nm,gm,nm]
        saved = rec["values"][[0,-1],4:]
        np.testing.assert_allclose(ref,saved,rtol=1e-5,atol=2e-6)
        maxerr = max(maxerr, float(abs(ref-saved).max()))
    return maxerr


def check_replay(packs):
    meta = read(OUT/"replay.json")
    check(meta["report"] == digest(OUT/"report.json") and meta["code"] == digest(HERE/"replay82.py")
          and meta["table"] == digest(OUT/"replay.csv")
          and meta["protocol"] == digest(HERE/"replay.yaml"), "changed replay")
    check(set(meta["groups"]) == set(packs), "replay scope")
    errors = [a["original_sample_max"] if a["original_sample_max"] is not None else a["cpu_max_abs"]
              for a in meta["groups"].values()]
    check(max(errors) < 1e-3, "feature replay by source")
    return sum(len(v["ids"]) for v in packs.values()), max(errors)


def main():
    setup()
    names, cuts, packs = collect()
    by_archive(packs)
    print("Verified transfer selections",flush=True)
    count,total = check_reports(names,cuts,packs)
    print("Verified metrics",count,total,flush=True)
    score_err = check_losses(locked(),packs)
    print("Max score error",score_err,flush=True)
    n,err = check_replay(packs)
    print("CPU replay",n,err,flush=True)
    paths = sorted(p for p in HERE.iterdir() if p.suffix in (".py",".yaml"))
    stats = {p.name:digest(p) for p in sorted(OUT.iterdir()) if p.suffix in (".csv",".json") and p.name!="audit.json"}
    write(OUT/"audit.json",dict(rows=count,macros=total,raw_checks=n,max_original_backend_check_error=err,
          max_probability_score_error=score_err,code={p.name:digest(p)for p in paths},files=stats))


if __name__ == "__main__":
    main()
