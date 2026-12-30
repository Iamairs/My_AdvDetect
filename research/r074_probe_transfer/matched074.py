"""离线解释。固定同一张受扰图和同一组母场景，比较两种读出。"""
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from base074 import A, S, TARGETS, SEEDS, stamp, check, write, signatures, hash_array
from metrics074 import ev, REPORT, XFER, scope_of, panel, subset, save, alias
from intervals074 import draws, limits, rates

SOURCES = ["vgg19", "resnet18", "vit_tiny_patch16"]
RULES = ["fixed", "same_fp"]
READOUTS = ("V_joint","R_joint","P_joint","score_state","md","V_response","R_response")


def compare_images(ref, other):
    for k in ("ids","scene","label","fold"):
        np.testing.assert_array_equal(ref[k],other[k],err_msg=k)
    for code in ("R","V","P","F","R2","V2","P2"):
        key=code+"_move"
        np.testing.assert_allclose(ref[key],other[key],rtol=1.e-5,atol=1.e-7,err_msg=key)


def geometry(normal):
    # 同一训练目标只换种子，和同一种子只换目标。每项先逐图比较。
    rows=[]
    pairs=("R_V","R2_V2","R_R2","V_V2","R_P","V_P")
    for key in ("dist_","cos_"):
        vals=[normal[key+p] for p in pairs]
        if key=="dist_":
            separation=np.minimum(*vals[:2])>np.maximum(*vals[2:4])
        else:
            separation=np.maximum(*vals[:2])<np.minimum(*vals[2:4])
        for p,v in zip(pairs,vals,strict=True):
            rows.append(dict(kind=key[:-1],pair=p,n=len(v),cross_both_more_different=int(separation.sum()),
                             median=np.median(v),p10=np.quantile(v,.1),p90=np.quantile(v,.9)))
    return rows


def align(panels):
    keep={t:{"normal":panels[t]["normal"]} for t in TARGETS}
    compare_images(keep["vgg19"]["normal"],keep["resnet18"]["normal"])
    for source,tag in product(SOURCES,XFER):
        key=source+"__"+tag
        a,b=[panels[t][tag if t==source else key] for t in ["vgg19","resnet18"]]
        ids,i,j=np.intersect1d(a["ids"],b["ids"],return_indices=True)
        check(len(ids)==len(set(ids)) and len(ids)>0,(source,tag,"missing overlap"))
        v,r=subset(a,i),subset(b,j)
        compare_images(v,r)
        for t,g in (("vgg19",v),("resnet18",r)):
            check(np.all(g["pred"]!=g["label"]),"target success")
            keep[t][key]=g
    return keep


def paired(keep, repetitions):
    # 对每个目标保留原有完整正常校准组，重抽时两边使用同样的场景次数。
    normal=keep["vgg19"]["normal"]
    w,lookup=draws(normal,A["seed"],repetitions)
    idx={tag:np.array([lookup[s] for s in g["scene"]]) for tag,g in keep["vgg19"].items()}
    groups={s:[s+"__"+k for k in XFER] for s in SOURCES}
    results={}
    responses=[]
    for t,g in keep.items():
        clean=g["normal"]
        for method in READOUTS:
            eq=limits(clean[method],idx["normal"],w,True)
            cuts={}
            for fold in S["folds"]:
                take=clean["fold"]!=fold
                fixed=limits(clean[method][take],idx["normal"][take],w)
                cuts[fold]=(fixed,eq)
            for source,tags in groups.items():
                pieces=[]
                for tag in tags:
                    m=g[tag]
                    p=rates(m,idx[tag],w,method,cuts)
                    pieces.append(p)
                    for rule,estimates in zip(RULES,p,strict=True):
                        responses.append(dict(target=t,source=source,condition=tag.split("__")[1],
                             method=method,rule=rule,n=len(m["ids"]),hit=int(round(estimates[0]*len(m["ids"]))),
                             id_hash=hash_array(m["ids"]),scenes=len(np.unique(m["scene"]))))
                results[t,source,method]=np.mean(pieces,axis=0)
    summary=[]
    for source,kind in product(SOURCES,S["primary"]):
        refs=[keep["vgg19"][tag] for tag in groups[source]]
        sizes=dict(occurrences=sum(len(v["ids"]) for v in refs),
                   unique_base_ids=len(np.unique(np.concatenate([v["ids"] for v in refs]))),
                   scenes=len(np.unique(np.concatenate([v["scene"] for v in refs]))),
                   min_condition=min(len(v["ids"]) for v in refs))
        for j,rule in enumerate(RULES):
            meta=dict(source=source,kind=kind,rule=rule,**sizes)
            effects=[]
            for target in TARGETS:
                own,other=alias(target)
                a,b=(results[target,source,key+"_"+kind][j] for key in (own,other))
                diff=a-b
                effects.append(diff)
                eff=np.isfinite(diff[1:])
                check(eff.sum()>0.99*repetitions,"insufficient bootstrap")
                lower,upper=np.nanquantile(diff[1:],A["interval"])
                summary.append(dict(**meta,target=target,own=a[0],swapped=b[0],difference=diff[0],
                                    lower=lower,upper=upper,draws=int(eff.sum())))
            # 两台上同模型减跨模型的差相加，即 V−R 的差在两台之间的变化。
            shift=effects[0]+effects[1]
            lower,upper=np.nanquantile(shift[1:],A["interval"])
            summary.append(dict(**meta,target="interaction",difference=shift[0],lower=lower,
                                upper=upper,draws=int(np.isfinite(shift[1:]).sum())))
    # 后补比较只更换读出分类器。两边同一方法、同一图、相同场景重抽次数。
    readers=[]
    for source,method in product(SOURCES,READOUTS):
        v=results["vgg19",source,method]
        r=results["resnet18",source,method]
        for j,rule in enumerate(RULES):
            delta=v[j]-r[j]
            effective=int(np.isfinite(delta[1:]).sum())
            check(effective>0.99*repetitions,"paired readout")
            lower,upper=np.nanquantile(delta[1:],A["interval"])
            readers.append(dict(source=source,rule=rule,method=method,vgg19=v[j,0],resnet18=r[j,0],
                                v_minus_r=delta[0],lower=lower,upper=upper,draws=effective))
    return responses,summary,readers


def run():
    lock=ev.complete()
    panels={t:scope_of(panel(t)[0],"confirm") for t in TARGETS}
    keep=align(panels)
    save("normal_geometry",geometry(keep["resnet18"]["normal"]))
    records,summary,readers=paired(keep,A["draws"])
    save("matched_conditions",records)
    save("matched_targets",readers)
    df=save("matched_sources",summary)
    print(stamp(),df[(df.rule=="fixed") & (df.target!="interaction")].to_string(index=False))
    write(REPORT/"matched.json",dict(at=stamp(),evaluation=lock,seeds=SEEDS,
          code=signatures("matched074.py","metrics074.py","intervals074.py")))


if __name__=="__main__":
    with threadpool_limits(2):
        run()
