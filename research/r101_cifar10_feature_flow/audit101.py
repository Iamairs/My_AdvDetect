"""Independent checks for the locked evaluations. No inference or weight selection."""
from pathlib import Path
import yaml
from scipy.stats import rankdata
from base101 import P, N, DS, NAME, OUT, HERE, np, arrays, check, save, digest, read, write, cuts
from replay101 import PAIR, KEY, Q, CAL, DIR, old_row, readout, restore, signature, r100, read_groups

ANALYSIS = yaml.safe_load((HERE/"分析.yaml").read_text(encoding="utf-8"))
TAGS, SOURCES = P["conditions"], P["sources"]
EVAL = OUT/"evaluation.json"


def load():
    manifest = read(EVAL)
    methods,fixed,ix = readout()
    check(manifest["signature"]==signature() and methods==manifest["methods"],"evaluation")
    np.testing.assert_array_equal(fixed,manifest["fixed"])
    roc = np.array(manifest["roc"])
    data = {}
    for key in PAIR:
        item,log = restore(*key)
        check(log==manifest["groups"][KEY[key]] and len(item["ids"])==log["n"],"group")
        check(len(np.unique(item["ids"]))==log["n"] and np.isfinite(item["values"]).all(),key)
        data[key] = item
    return methods,fixed,roc,data


def independent_auc(neg,pos):
    # Rank sum with half credit for ties. No searchsorted or previous ROC code.
    n = len(pos)
    r = rankdata(np.vstack((neg,pos)),axis=0,method="average")
    return (r[-n:].sum(0)-n*(n+1)/2)/(len(neg)*n)


def audit():
    methods,fixed,roc,packs = load()
    base = packs[NAME,"normal"]
    neg = base["values"]
    cal = arrays(CAL)
    ref = arrays(r100.OUT/DS/NAME/"source.npz")
    ix = readout()[2]
    all_cal = np.column_stack([cal["values"],ref["values"][:,ix]])
    check(len(neg)==N["test"] and len(all_cal)==N["cal"],"sample sizes")
    np.testing.assert_array_equal(np.partition(all_cal,950,axis=0)[950],fixed)
    np.testing.assert_array_equal(np.partition(neg,1899,axis=0)[1899],roc)
    np.testing.assert_array_equal((neg>roc).sum(0),np.full(len(methods),100))
    np.testing.assert_array_equal((all_cal>fixed).sum(0),np.full(len(methods),49))
    np.testing.assert_array_equal(np.bincount(base["label"]),np.full(10,200))
    np.testing.assert_array_equal(base["views"][:,0],base["archived"])
    original = OUT/"scores"/"normal.npz"
    if original.exists():
        check(digest(original)==read(original.with_suffix(".json"))["sha"],"first replay")
        for k,v in arrays(original).items():
            np.testing.assert_array_equal(base[k],v)
    old,names,ct,history = read_groups(DS,NAME)
    checks,reference = [],[]
    for (src,tag),g in packs.items():
        v = g["values"]
        ix_clean = np.searchsorted(base["ids"],g["ids"])
        for key in ("ids","scene","label"):
            np.testing.assert_array_equal(base[key][ix_clean],g[key])
        if tag!="normal":
            check(np.all(base["views"][ix_clean,0]==g["label"]) and
                  np.all(g["views"][:,0]!=g["label"]) and np.all(g["archived"]!=g["label"]),"misclass")
        x,info = old_row(src,tag)
        np.testing.assert_array_equal(x["values"][:,ix],v[:,-len(ix):])
        for key,path in (("flow","curve_original"),("transport","curve_conditional")):
            np.testing.assert_allclose(g[path].mean(1),v[:,methods.index(key)],rtol=1e-10)
        for col,backup in (("start","flow_01"),("end","back_01"),("start","chord_01")):
            np.testing.assert_allclose(v[:,methods.index(col)],v[:,methods.index(backup)],rtol=1e-9,atol=1e-12)
        if src==NAME:
            prior = old[tag]
            np.testing.assert_array_equal(prior["views"],g["views"])
            np.testing.assert_array_equal(prior["ids"],g["ids"])
            for key,oldkey,scale in [("within_md","within_md",1),("md_deep","ordinary_md",512)]:
                j,l = methods.index(key),names.index(oldkey)
                a,b = v[:,j],prior["values"][:,l]
                if scale==1:
                    np.testing.assert_array_equal(a,b)
                else:
                    np.testing.assert_allclose(a/scale,b,rtol=1.e-5)
                np.testing.assert_array_equal(a>fixed[j],b>ct[l])
                np.testing.assert_array_equal(a>roc[j],b>cuts(old["normal"]["values"][:,l]))
                reference.append(dict(group=tag,method=key,n=len(a),observed=history[tag]["n"],
                                 max_abs=np.max(abs(a/scale-b)),fixed_difference=0,roc_difference=0))
        if tag!="normal":
            auc = independent_auc(neg,v)
            for j,m in enumerate(methods):
                checks.append(dict(source=src,condition=tag,method=m,n=len(v),auc=auc[j],
                    tp5=int(np.sum(v[:,j]>roc[j])),tp=int(np.sum(v[:,j]>fixed[j]))))
    save(OUT/"rank_check.csv",checks)
    save(OUT/"r088_check.csv",reference)
    record = dict(evaluation=digest(EVAL),code=digest(HERE/"audit101.py"),checks=len(checks),
                  tables={f:digest(OUT/f) for f in ("rank_check.csv","r088_check.csv")})
    write(OUT/"audit.json",record)
    print("Checked all score files, thresholds, sample IDs and reference decisions",record)


if __name__=="__main__":
    audit()
