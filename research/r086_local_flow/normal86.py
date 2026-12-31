"""Fixed-line diagnostics on normal folds only, including CPU and GPU one-image smoke tests."""
import yaml
from pack86 import (load, compute, CFG, METHODS, FOLDER, HERE, prev, np, torch, prior, base,
                    digest, read, write, check)
from detect86 import SingleDetector
from replay86 import save

V = yaml.safe_load((HERE/"validation.yaml").read_text(encoding="utf-8"))


def main():
    asset,cuts=load()
    d=base.old.reader()
    images=d.clean("normal")
    meta=base.prev.archived("normal",base.archive.inventory(),base.archive.load("head",base.archive.inventory()),
                            evaluation=True)
    np.testing.assert_array_equal(meta["ids"],np.arange(len(images)))
    records=[]
    fields={}
    pace=d.Pace()
    for fold in V["normal_folds"]:
        keep=meta["fold"]==fold
        data=compute(asset,images[keep],pace)
        if fold==base.S["fold"]:
            with np.load(FOLDER/"normal.npz",allow_pickle=False) as f:
                np.testing.assert_allclose(data["values"],f["values"],rtol=1.e-5,atol=1.e-7)
                np.testing.assert_array_equal(f["ids"],meta["ids"][keep])
        np.testing.assert_array_equal(data["views"][:,0],meta["pred"][keep])
        np.testing.assert_array_equal(meta["label"][keep],d.labels("normal")[keep])
        fields[fold]=data
        print(fold,len(data["values"]), (data["values"]>cuts).sum(0),flush=True)
    groups={"fold"+str(k):np.flatnonzero(meta["fold"]==k) for k in fields}
    all_ids=np.concatenate(list(groups.values()))
    check(len(np.unique(all_ids))==len(images),"normal coverage")
    values=np.vstack([x["values"] for x in fields.values()])[np.argsort(all_ids)]
    views=np.vstack([x["views"] for x in fields.values()])[np.argsort(all_ids)]
    np.testing.assert_array_equal(views[:,0],meta["pred"])
    groups["pooled"]=np.arange(len(images))
    for name,ii in groups.items():
        truth=meta["label"][ii]
        vehicle=[(s,truth==i) for i,s in enumerate(prior.INFO["classes"])]
        error=truth!=views[ii,0]
        changed=(views[ii,1:]!=views[ii,:1]).any(1)
        for subset,take in [("all",np.ones(len(ii),bool)),("wrong",error),("correct",~error),
                            ("switched",changed),("same",~changed),*vehicle]:
            if not take.any():
                continue
            for j,method in enumerate(METHODS):
                y=values[ii[take],j]
                records.append(dict(group=name,subset=subset,method=method,n=len(y),wrong=sum(error[take]),
                          changed=sum(changed[take]),fp=int(sum(y>cuts[j])),fpr=np.mean(y>cuts[j]),
                          nscenes=len(np.unique(meta["scene"][ii[take]])),median=np.median(y),
                          p95=np.percentile(y,95),cut=cuts[j]))
    save("normal_folds.csv",records)
    np.savez_compressed(FOLDER/"normal_folds.npz",values=values,views=views,
                        **{k:meta[k] for k in ("ids","scene","fold","label","pred")})
    # These images are chosen at uniform index spacing using no scores or attack information.
    idx=np.linspace(0,len(images)-1,V["single_chip_checks"],dtype=int)
    tests=[]
    torch.set_num_threads(prev.T["threads"])
    for mode in ("matrix","neural"):
        j=METHODS.index(mode)
        for device in ("cuda","cpu"):
            m=SingleDetector(FOLDER,mode,device)
            for i in idx:
                r=m.detect(images[i:i+1])
                tests.append(dict(mode=mode,device=device,id=i,reference=values[i,j],value=r["score"],
                                  relative=abs(r["score"]/float(values[i,j])-1),
                                  prediction_changed=int(r["prediction"]!=prior.INFO["classes"][views[i,0]]),
                                  alarm_changed=int(r["alarm"]!=bool(values[i,j]>cuts[j]))))
            part=tests[-len(idx):]
            print(mode,device,"max rel",max(t["relative"] for t in part),"changed",sum(t["alarm_changed"] for t in part))
    save("single.csv",tests)
    write(FOLDER/"normal_check.json",dict(code=digest(HERE/"normal86.py"),spec=digest(HERE/"validation.yaml"),
          runner=digest(HERE/"detect86.py"),lock=digest(FOLDER/"lock.json"),
          files={k:digest(FOLDER/k) for k in ("normal_folds.csv","normal_folds.npz","single.csv")}))


if __name__=="__main__":
    main()
