"""按目标、操作、攻击来源对齐样本。没有阈值或模型选择。"""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from base074 import (A, OUT, S, TARGETS, SEEDS, b, digest, hash_array, check, op, read, write,
                     signatures, stamp, ORIG)
from metrics074 import (ev, cal, COLUMNS, PROBES, SHORT, TAGS, XFER, SCOPES, NORMALS, REPORT,
                       scope_of, families, panel, subset, measure,
                       alignment, alias, metrics, pool, thresholds, save)


def high_confidence(z):
    e = np.exp(z.astype(np.float64)-z.max(axis=1,keepdims=True))
    return (1/e.sum(1)) >= A["confidence_min"]


def paired_counts(hit, other, keep):
    a, z = hit[keep], other[keep]
    return dict(n=len(a), own_only=int((a&~z).sum()), swapped_only=int((z&~a).sum()),
                both=int((a&z).sum()), neither=int((~a&~z).sum()))


def explain(target,g,q,scope):
    own, other = alias(target)
    stats, pair, details = [],[],[]
    pred = g["normal"]["pred"]
    label = g["normal"]["label"]
    check(len(pred)==len(label), "ordinary")
    for tag, row in g.items():
        n = len(row["ids"])
        if n==0:
            continue
        pre = row["pred"]
        meta = dict(target=target, scope=scope, tag=tag)
        for key in PROBES:
            move = row[key+"_move"]
            a = row[key+"_response"]
            after = row[key+"_after"]
            stats.append(dict(**meta, probe=key, n=n, orig_wrong=int((pre!=row["label"]).sum()),
                after_wrong=int((after!=row["label"]).sum()), flips=int((after!=pre).sum()),
                move_median=np.median(move), mean_response=np.mean(a), med_response=np.median(a),
                p95_response=np.quantile(a,.95), relative_median=np.median(a/np.maximum(move**2,1e-12))))
        stable = (pre==row[own+"_after"]) & (pre==row[other+"_after"])
        masks = {"all":np.ones(n,bool), "unchanged_both":stable,
                 "unrepaired_both":(row[own+"_after"]!=row["label"])&(row[other+"_after"]!=row["label"]),
                 "high_conf": high_confidence(row["z"])}
        if tag in NORMALS:
            masks = {"all":np.ones(n,bool),"error":pre!=row["label"],"correct":pre==row["label"]}
        for kind in S["primary"]:
            for suffix in ["","2"]:
                for rule in ["fixed","same_fp"]:
                    keys = [own+suffix+"_"+kind,other+suffix+"_"+kind]
                    hits = [row[k] > thresholds(q,g["normal"],k,rule)[row["fold"]] for k in keys]
                    for group,keep in masks.items():
                        pair.append(dict(**meta, kind=kind, rule=rule, seed=SEEDS[int(bool(suffix))],
                                         subset=group,**paired_counts(*hits,keep)))
        own_r, other_r = row[own+"_response"],row[other+"_response"]
        # 不把响应直接跨分类器除。固定目标比较换权重前后。
        details.append(dict(**meta,n=n,own_lower=int((own_r<other_r).sum()),
                    median_paired_ratio=np.median(other_r/np.maximum(own_r,1e-15)),
                    **{k:np.median(v) for k,v in row.items() if k.startswith(("cos_", "dist_"))}))
    return stats, pair, details


def post_reflection(target,g,q):
    """事后分组。检测分数、阈值和全体分母保持不变。"""
    logs=[]
    for tag,block in g.items():
        if tag in NORMALS:
            continue
        check((block["pred"]!=block["label"]).all(),"initial misclassification")
        for key in PROBES:
            wrong=block[key+"_after"]!=block["label"]
            same=block[key+"_after"]==block["pred"]
            for rule in ("fixed","same_fp"):
                name=key+"_joint"
                limit=thresholds(q,g["normal"],name,rule)[block["fold"]]
                hit=block[name]>limit
                logs.append(dict(target=target,tag=tag,rule=rule,probe=key,n=len(wrong),
                                hit=int(hit.sum()),still_wrong=int(wrong.sum()),
                                still_hit=int((wrong&hit).sum()),unchanged=int(same.sum()),
                                unchanged_hit=int((same&hit).sum())))
    return logs


def same_images(panels):
    # 对两个模型实际接收相同像素的行比较。每个来源的缓存由 evaluate074 核验。
    rows=[]
    tags = [(k,k,k,"ordinary") for k in NORMALS]
    for tag in XFER:
        tags.extend([(tag,"vgg19__"+tag,tag,"vgg19"),
                     ("resnet18__"+tag,tag,tag,"resnet18"),
                     ("vit_tiny_patch16__"+tag,"vit_tiny_patch16__"+tag,tag,"vit_tiny_patch16")])
    tags.extend([(tag,tag,tag,"same_base") for tag in TAGS])
    (vg,vq),(rg,rq) = (panels[t] for t in ["vgg19","resnet18"])
    for vt,rt,tag,source in tags:
        v,r = vg[vt],rg[rt]
        ids,iv,ir = np.intersect1d(v["ids"],r["ids"],return_indices=True)
        check(len(ids)==len(set(ids)),tag)
        for k in ["fold","scene","label"]:
            np.testing.assert_array_equal(v[k][iv],r[k][ir])
        if source!="same_base":
            for k in ["R_move","V_move","P_move","F_move","R2_move","V2_move","cos_R_V"]:
                np.testing.assert_allclose(v[k][iv], r[k][ir], rtol=1e-5,atol=1e-7)
        for k in ["R_response","V_response","R_joint","V_joint","score_state","md","P_joint"]:
            for rule in ["fixed","same_fp"]:
                for target,q,groups,row,i in (("vgg19",vq,vg,v,iv),("resnet18",rq,rg,r,ir)):
                    th = thresholds(q,groups["normal"],k,rule)
                    h = row[k][i] > th[row["fold"][i]]
                    rows.append(dict(source=source,tag=tag,method=k,rule=rule,target=target,n=len(ids),
                                     alarm=int(h.sum()),same_prediction=int((v["pred"][iv]==r["pred"][ir]).sum()),
                                     id_hash=hash_array(ids)))
    return rows


def both_sources(target, g, q):
    rows=[]
    for source in TARGETS[target]["sources"]:
        for tag in XFER:
            k = source+"__"+tag
            a, b0 = g[tag], g[k]
            ids,ix,jx = np.intersect1d(a["ids"],b0["ids"],return_indices=True)
            masks = {"all":np.ones(len(ids),bool),"same_class":a["pred"][ix]==b0["pred"][jx]}
            for subset_name, mask in masks.items():
                if not mask.any():
                    continue
                for key in ["R","V","P","F"]:
                    r = key+"_response"
                    direct_larger = int((a[r][ix[mask]]>b0[r][jx[mask]]).sum())
                    for role,s,j in (("direct",a,ix[mask]),("transfer",b0,jx[mask]),
                                      ("base",g["normal"],alignment(g["normal"],ids[mask]))):
                        vals = {}
                        for method in [r,key+"_joint","score_state"]:
                            limit=thresholds(q,g["normal"],method,"fixed")
                            vals[method] = int((s[method][j] > limit[s["fold"][j]]).sum())
                        rows.append(dict(target=target,source=source,tag=tag,subset=subset_name,
                             probe=key,role=role,n=len(j),direct_larger=direct_larger,
                             movement=np.median(s[key+"_move"][j]),response=np.median(s[r][j]),
                             response_hits=vals[r],joint_hits=vals[key+"_joint"],score_hits=vals["score_state"]))
    return rows


def pilot_check(g, q):
    # 独立重放 0 折，核对 r073 主种子。此处不把旧预检合并进主结果。
    results=[]
    for tag, row in g.items():
        prev = pool(b.seed_dir(ORIG)/"observations"/(tag+".npz"))
        obs = pool(op.OUT/"ordinary"/str(SEEDS[0])/"observations"/(tag+".npz"))
        old = pool(op.OUT/"conditional"/str(SEEDS[0])/"observations"/(tag+".npz"))
        for k in ["ids","label","scene","pred"]:
            np.testing.assert_array_equal(row[k],prev[k],err_msg=tag)
        for k,v in [("R_response",obs["sensor"]),("R_joint",old["sensor_score_joint"]),
                    ("score_state",old["score_state"]),("md",prev["md"])]:
            np.testing.assert_allclose(row[k],v,rtol=0.0003,atol=1e-6,err_msg=tag+"_"+k)
            limit=q["limits"]["pilot"]["fixed"][k]
            changed=int(((row[k]>limit)!=(v>limit)).sum())
            check(changed==0,(tag,k,"alarm replay"))
            results.append(dict(tag=tag,method=k,n=len(v),alarm=int((row[k]>limit).sum()),
                                changed=changed,max_relative=float(np.max(np.abs(row[k]-v)/np.maximum(1,np.abs(v))))))
    return results


def run():
    lock=ev.complete()
    summary,cells,controls,stats,pairs,details,other,limits=[],[],[],[],[],[],[],[]
    main={}
    post=[]
    for target in TARGETS:
        full,q=panel(target)
        for scope in SCOPES:
            g=scope_of(full,scope)
            t0,t1,t2=metrics(target,scope,g,q)
            summary.extend(t0)
            cells.extend(t1)
            controls.extend(t2)
            for rule in A["rules"]:
                for m in COLUMNS:
                    vals=thresholds(q,g["normal"],m,rule)
                    for fold in sorted(set(g["normal"]["fold"])):
                        limits.append(dict(scope=scope,target=target,rule=rule,method=m,test_fold=fold,cut=vals[fold]))
            if scope in ["confirm","pilot"]:
                for dst,src in zip([stats,pairs,details],explain(target,g,q,scope),strict=True):
                    dst.extend(src)
            if scope=="pilot" and target=="resnet18":
                save("pilot_audit",pilot_check(g,q))
            if scope=="confirm":
                main[target]=(g,q)
                other.extend(both_sources(target,g,q))
                post.extend(post_reflection(target,g,q))
            print(stamp(),target,scope,len(t0),len(t1),flush=True)
        for name in ["fit","dev","cal17"]:
            a=pool(cal.path(target,name))
            for code in PROBES:
                stats.append(dict(target=target,tag=name,scope="source",probe=code,n=len(a["ids"]),
                       move_median=np.median(a[code+"_move"]),mean_response=np.mean(a[code+"_response"]),
                       med_response=np.median(a[code+"_response"]),p95_response=np.quantile(a[code+"_response"],.95),
                       flips=int((a[code+"_after"]!=a["pred"]).sum())))
    for name,table in [("summary",summary),("detail",cells),("controls",controls),("thresholds",limits),
                       ("motion",stats),("pair_alarms",pairs),("geometry",details),("same_images",same_images(main)),
                       ("source_overlap",other),("after_reflection",post)]:
        save(name,table)
    write(REPORT/"binding.json",dict(at=stamp(), evaluation=lock, code=signatures("metrics074.py","analyze074.py")))
    print(stamp(),"ready",flush=True)


if __name__=="__main__":
    with threadpool_limits(b.R["threads"]):
        run()
