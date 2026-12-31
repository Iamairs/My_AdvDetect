"""Post-hoc mechanism checks. Scores on rounded images never enter calibration or main metrics."""
from contrasts86 import (DST, Q, NAMES, writer, locked, same_group)
from local86 import np, P, S, OUT, HERE, base, read, write, digest, indices, check
from report86 import collect as initial
from report85 import report
from report82 import panels, summary_groups, auc


def collect():
    cuts=locked()
    initial_scores=initial()[0]
    info=read(DST/"evaluation.json")
    check(info["lock"]==digest(DST/"lock.json") and info["prior"]==digest(OUT/"evaluation.json")
          and info["runner"]==digest(HERE/"evaluate86.py"),"contrasts")
    packs,rounded={},{}
    for tag,r in info["groups"].items():
        p=DST/"scores"/(tag+".npz")
        check(digest(p)==r["sha"] and r["n"]>0,tag)
        with np.load(p,allow_pickle=False) as f:
            d=dict(f)
        if tag.endswith("_8bit"):
            rounded[tag[:-5]]=d
            continue
        ref=initial_scores[tag]
        same_group(d,ref)
        for k in ("ids","scene","pred","label"):
            np.testing.assert_array_equal(d[k],ref[k])
        packs[tag]=d
    check(set(rounded)==set(Q["quantized"]) and set(packs)==set(initial_scores),"groups")
    return packs,cuts,indices(packs["normal"]["values"],S["alpha"]),rounded


def mechanism(packs,cuts,limits,rounded):
    first=NAMES.index("local_raw")
    fixed=NAMES.index("raw_frozen")
    i,j=NAMES.index("raw_shift"),NAMES.index("center_original_units")
    rows,subset,paired,quant=[],[],[],[]
    leading=["local_raw","local_transport","raw_center","raw_gaussian","raw_frozen","raw_deep","raw_mid",
             "raw_zero","raw_hidden","raw_one","md_signed","raw_shift","center_original_units"]
    def inspect(tag,d):
        np.testing.assert_array_equal(d["pred"],d["views"][:,0])
        y=d["values"]
        changed=(d["views"][:,1:]!=d["views"][:,:1]).any(1)
        recovered=(d["views"][:,1:]==d["label"][:,None]).any(1)
        np.testing.assert_allclose(y[:,first],y[:,fixed]+d["switch_size"]+d["interaction"],
                                   rtol=1.e-4,atol=2.e-6)
        np.testing.assert_allclose(y[~changed,first],y[~changed,fixed],rtol=1.e-5,atol=1.e-7)
        np.testing.assert_allclose(y[~changed,i],y[~changed,j],rtol=1.e-4,atol=1.e-8)
        v=y[:,first]>limits[first]
        f=y[:,fixed]>limits[fixed]
        rows.append(dict(group=tag,n=len(v),any_switch=sum(changed),any_correct=sum(recovered),
                         raw_tp5=sum(v),raw_if_same=sum(v&~changed),raw_if_change=sum(v&changed),
                         raw_if_never_correct=sum(v&~recovered),fixed_tp5=sum(f),raw_only=sum(v&~f),
                         frozen_only=sum(f&~v),switch_only=sum(changed&~v),median=np.median(y[:,first]),
                         fixed_cls_median=np.median(y[:,fixed]),switch_term_median=np.median(d["switch_size"])))
        masks={"all":np.ones_like(changed),"same_prediction":~changed,"changed":changed,
               "no_recovery":~recovered}
        for key,take in masks.items():
            if not take.any():
                continue
            for name in leading:
                col=NAMES.index(name)
                x=y[take,col]
                subset.append(dict(group=tag,subset=key,method=name,n=len(x),hits5=int(sum(x>limits[col])),
                            tpr5=np.mean(x>limits[col]),fixed_hits=int(sum(x>cuts[col])),
                            fixed_rate=np.mean(x>cuts[col]),median=np.median(x)))
    for tag,d in packs.items():
        inspect(tag,d)
    for tag,d in rounded.items():
        original=packs[tag]
        for k in ("ids","label","scene"):
            np.testing.assert_array_equal(original[k],d[k])
        success=d["pred"]!=d["label"]
        inspect(tag+"_8bit_success",{k:v[success] for k,v in d.items()})
        for col,name in enumerate(NAMES):
            x=original["values"][success,col]
            y=d["values"][success,col]
            normal=packs["normal"]["values"][:,col]
            quant.append(dict(attack=tag,method=name,total=len(success),still_wrong=len(x),
                         float_tp=int(sum(x>limits[col])),quant_tp=int(sum(y>limits[col])),
                         float_tpr=np.mean(x>limits[col]),quant_tpr=np.mean(y>limits[col]),
                         float_auc=auc(normal,x),quant_auc=auc(normal,y),fixed_float=np.mean(x>cuts[col]),
                         fixed_quant=np.mean(y>cuts[col])))
    for src in base.old.P["sources"]:
        for name in leading:
            pos=NAMES.index(name)
            matched=[]
            for tag in base.old.P["transfer_conditions"]:
                x,y=packs[tag],packs[src+"__"+tag]
                ids,ii,jj=np.intersect1d(x["ids"],y["ids"],return_indices=True)
                for f in ("scene","label"):
                    np.testing.assert_array_equal(x[f][ii],y[f][jj])
                matched.append(dict(source=src,attack=tag,method=name,n=len(ids),
                    direct=np.mean(x["values"][ii,pos]>limits[pos]),
                    transfer=np.mean(y["values"][jj,pos]>limits[pos])))
            paired+=matched+[dict(source=src,attack="six",method=name,n=sum(x["n"] for x in matched),
                             **{k:np.mean([r[k] for r in matched]) for k in ("direct","transfer")})]
    simple=[]
    clean=packs["normal"]
    def changes(d):
        return (d["views"][:,1:]!=d["views"][:,:1]).sum(1)
    for source,tag,key in panels():
        y=changes(packs[key])
        x=changes(clean)
        simple.append(dict(source=source,attack=tag,n=len(y),any_change=int(sum(y>0)),
                           rate=np.mean(y>0),normal_fp=int(sum(x>0)),fpr=np.mean(x>0),auc=auc(x,y)))
    extra={"response.csv":rows,"subsets.csv":subset,"matched.csv":paired,"grid.csv":quant,"changes.csv":simple}
    for file,table in extra.items():
        writer(file,table)
    return tuple(extra)


def main():
    packs,cuts,limits,rounded=collect()
    files=report(packs,cuts,limits,NAMES,writer,Q)+mechanism(packs,cuts,limits,rounded)
    write(DST/"report.json",dict(code=digest(HERE/"explain86.py"),source=digest(DST/"evaluation.json"),
          files={key:digest(DST/key) for key in files}))


if __name__=="__main__":
    main()
