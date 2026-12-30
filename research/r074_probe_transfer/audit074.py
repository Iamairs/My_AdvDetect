"""用独立阈值、成对秩统计和归档记录核查页面对应的全部工作点。"""
from collections import Counter
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from base074 import S, A, SEEDS, TARGETS, OUT, b, check, read, write, digest, stamp, signatures
from metrics074 import REPORT, COLUMNS, NORMALS, SCOPES, families, pool, ev, cal


def load(file):
    data=pd.read_csv(REPORT/(file+".csv"),encoding="utf-8",keep_default_na=False,na_values=[""])
    if "reference" in data:
        data["reference"]=data["reference"].fillna("")
    return data


def check_auc(pos, neg):
    if len(pos)==0 or len(neg)==0:
        return np.nan
    n=len(pos)
    r=rankdata(np.r_[pos,neg],method="average")[:n]
    return (r.sum()-n*(n+1)/2)/(n*len(neg))


def indices(g,q,scope):
    if scope=="confirm":
        return g["fold"]>0
    if scope=="pilot":
        take=g["fold"]==0
        # 此筛选只适用于整个 2425 张正常图池。
        if len(g["ids"])==sum(S["fold_n"]) and "serial" not in g:
            take=take & ~np.isin(g["ids"],q["cal_ids"]["pilot"])
        return take
    return g["fold"]==int(scope[-1])


def hard_rank(v,rate):
    r=math.ceil((len(v)+1)*(1-rate))
    return sorted(v)[r-1]


def difference(old,actual):
    return abs(float(old)-float(actual))


def verify_metrics(target,counts):
    # 主程序用 searchsorted 和分组阈值，这里逐折重算、用秩独立复核。
    src=pool(cal.path(target,"cal17"))
    n=pool(cal.path(target,"normal"))
    q=read(cal.DEST/target/"thresholds.json")
    data={"normal":n}
    for tag in ev.groups(target):
        row=pool(ev.path(target,tag))
        if tag in NORMALS:
            if tag=="external":
                check(not np.isin(row["scene"],n["scene"][q["cal_ids"]["pilot"]]).any(),"external overlap")
        else:
            ids=row["ids"]
            check((n["pred"][ids]==row["label"]).all() and (row["pred"]!=row["label"]).all(),tag)
            check(np.array_equal(n["fold"][ids],row["fold"]),"fold verification")
            check(np.array_equal(n["scene"][ids],row["scene"]),"scene verification")
        data[tag]=row
    namecol=["scope","method","rule"]
    def indexed(file,extra):
        d=load(file)
        return d[d.target==target].set_index(namecol+extra,verify_integrity=True).to_dict("index")
    summary=indexed("summary",[])
    detail=indexed("detail",["tag"])
    control=indexed("controls",["group","subset"])
    limits=indexed("thresholds",["test_fold"])
    for sc in SCOPES:
        masks={k:indices(v,q,sc) for k,v in data.items()}
        orig=masks["normal"]
        size=int(orig.sum())
        check(size=={"pilot":472,"confirm":1629,"fold1":811,"fold2":818}[sc],sc)
        if sc=="confirm":
            check(int(masks["external"].sum())==2006,"unseen")
            check(len(set(n["scene"][orig]))==313,"n_scene")
        for k in COLUMNS:
            base=n[k][orig]
            neg_err=base[n["pred"][orig]!=n["label"][orig]]
            metrics={}
            for tag in data:
                if tag in NORMALS:
                    continue
                v=data[tag]
                raw=v[k][masks[tag]]
                matched=n[k][v["ids"][masks[tag]]]
                noisy=data["noise_8"][k][masks["noise_8"]]
                metrics[tag]=[check_auc(raw,base),check_auc(raw,neg_err),check_auc(raw,matched),
                              check_auc(raw,noisy)]
                counts["rank_auc"]+=4
            for rule in A["rules"]:
                key=(sc,k,rule)
                sr=summary[key]
                rate=S["strict_alpha"] if "strict" in rule else S["main_alpha"]
                if rule=="same_fp":
                    rank=len(base)-int(len(base)*rate)-1
                    cuts=[sorted(base)[rank]]*3
                elif rule.startswith("source"):
                    cuts=[hard_rank(src[k],rate)]*3
                else:
                    cuts=[hard_rank(n[k][idx],rate) for idx in
                          [q["cal_ids"]["pilot"],np.flatnonzero(n["fold"]==2),np.flatnonzero(n["fold"]==1)]]
                for f in set(n["fold"][orig]):
                    cut=limits[(*key,int(f))]["cut"]
                    np.testing.assert_allclose(cut,cuts[f],rtol=3.e-14,atol=1e-14)
                    counts["thresholds"]+=1
                positives={}; basehits=n[k]>np.take(cuts,n["fold"])
                for tag,v in data.items():
                    mask=masks[tag]
                    alarm=v[k]>np.take(cuts,v["fold"])
                    fp=int((mask&alarm).sum())
                    npt=int(mask.sum())
                    if tag in NORMALS:
                        check(difference(sr[tag],fp/npt)<1e-12,(key,tag))
                        wrong=v["pred"]!=v["label"]
                        subsets={"wrong":mask&wrong,"correct":mask&~wrong,"all":mask}
                        if tag=="external":
                            for i in np.unique(v["label"][mask]):
                                subsets["class_"+str(i)]=mask&(v["label"]==i)
                        if tag in S["controls"][1:]:
                            old=v["ids"]
                            good=mask & ~wrong & (n["pred"][old]==n["label"][old])
                            r=control[(*key,tag,"correct_both")]
                            # 位 0 表示当前报警，位 1 表示加噪前报警。
                            tally=np.bincount((2*basehits[old]+alarm)[good],minlength=4)
                            check((r["n"],r["alarm"],r["before"],r["emerged"],r["cleared"])==
                                  (int(good.sum()),tally[1]+tally[3],tally[2]+tally[3],tally[1],tally[2]),
                                  (key,tag,"paired ordinary"))
                            counts["paired_controls"]+=1
                        for name,take in subsets.items():
                            got=control[(*key,tag,name)]
                            check(got["n"]==take.sum() and got["alarm"]==(take&alarm).sum(),(key,tag,name))
                            counts["controls"]+=1
                        if tag=="normal":
                            check(sr["normal_fp"]==fp and sr["normal_n"]==npt,"ordinary FP")
                            check(sr["natural_wrong_n"]==int((mask&wrong).sum()) and
                                  sr["natural_wrong_fp"]==int((mask&wrong&alarm).sum()),"wrong FP")
                    else:
                        r=detail[(*key,tag)]
                        check(r["n"]==npt and r["hit"]==fp,(key,tag,"counts"))
                        seen=basehits[v["ids"]]
                        check(r["base_fp"]==int((mask&seen).sum()) and
                              r["new_hit"]==int((mask&alarm&~seen).sum()),(key,tag,"new"))
                        for col,expected in zip(("auc","vs_natural_error","matched_auc","vs_uniform"),metrics[tag],strict=True):
                            if np.isnan(expected):
                                check(pd.isna(r[col]),"missing")
                            else:
                                check(difference(r[col],expected)<1e-12,(key,tag,col))
                        if npt:
                            check(difference(r["tpr"],fp/npt)<1e-12,(key,tag))
                        positives[tag]=(fp,npt)
                        counts["attack_rows"]+=1
                for group,tags in families(target).items():
                    hits=np.array([positives[t] for t in tags])
                    check(sr[group+"_hit"]==hits[:,0].sum() and sr[group+"_n"]==hits[:,1].sum(),"denominators")
                    if hits[:,1].min()>0:
                        check(difference(sr[group],np.mean(hits[:,0]/hits[:,1]))<1e-12,"equal weighting")
                        check(difference(sr[group+"_auc"],np.mean([metrics[k][0] for k in tags]))<1e-12,"AUROC")
                        check(difference(sr[group+"_uniform_auc"],np.mean([metrics[k][3] for k in tags]))<1e-12,"uniform AUROC")
                counts["summary_rows"]+=1
    print(stamp(),target,dict(counts),flush=True)


def verify_ci():
    s=load("summary")
    x=load("paired_intervals")
    for target in TARGETS:
        for rule in ["fixed","same_fp"]:
            a=s[(s.target==target)&(s.rule==rule)&(s.scope=="confirm")].set_index("method")
            i=x[(x.target==target)&(x.rule==rule)]
            for tag in list(families(target))+NORMALS:
                for row in i[i.group==tag].itertuples():
                    score=a.loc[row.method,tag]
                    if row.reference=="best_simple":
                        suffix=row.method.split("_")[1]
                        score-=max(a.loc["P_"+suffix,tag],a.loc["F_"+suffix,tag])
                    elif row.reference:
                        score-=a.loc[row.reference,tag]
                    check(difference(row.point,score)<1e-12 and row.lower<=row.upper,tag)
                    check(row.draws>0.99*A["draws"],"bootstrap")
    return len(x)


def verify_matched(counts):
    left=load("same_images")
    left=left[left.source.isin(["vgg19","resnet18","vit_tiny_patch16"])]
    right=load("matched_conditions").rename(columns={"condition":"tag"})
    keys=["target","source","tag","rule","method"]
    result=left.merge(right,on=keys,suffixes=("_group","_match"),validate="one_to_one")
    check(len(left)==len(right)==len(result)==504,"matched inputs")
    check((result.n_group==result.n_match).all() and (result.alarm==result.hit).all(),"matched counts")
    check((result.id_hash_group==result.id_hash_match).all(),"matched identity")
    result["tpr"]=result.hit/result.n_match
    # 不使用共同输入汇总程序的比率，从独立输出的检出分子重新算两台读出的差。
    d=load("matched_targets").set_index(["source","rule","method"],verify_integrity=True)
    means=result.groupby(["source","rule","method","target"]).tpr.mean().unstack("target")
    check(len(means)==len(d)==42 and set(means.index)==set(d.index),"readout coverage")
    d=d.loc[means.index]
    np.testing.assert_allclose(means.vgg19,d.vgg19,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(means.resnet18,d.resnet18,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(means.vgg19-means.resnet18,d.v_minus_r,rtol=0,atol=1.e-12)
    check((d.lower<=d.upper).all() and (d.draws>.99*A["draws"]).all(),"readout intervals")
    counts["matched_readouts"]=len(d)
    rows=load("matched_sources")
    counts["matched_conditions"]=len(result)
    for row in rows.itertuples():
        masked=result[(result.source==row.source)&(result.rule==row.rule)]
        shift=0.
        for t,native,alt in [("vgg19","V","R"),("resnet18","R","V")]:
            a=masked[masked.target==t]
            p=a[a.method==native+"_"+row.kind]
            r=a[a.method==alt+"_"+row.kind]
            check(len(p)==len(r)==6 and p.n_match.sum()==row.occurrences,"macro size")
            check(min(p.n_match)==row.min_condition,"condition size")
            diff=p.tpr.mean()-r.tpr.mean()
            shift+=diff
            if row.target==t:
                np.testing.assert_allclose([row.own,row.swapped,row.difference],
                       [p.tpr.mean(),r.tpr.mean(),diff],atol=1.e-12,rtol=1.e-12)
        if row.target=="interaction":
            check(abs(shift-row.difference)<1.e-12,"interaction")
        check(row.lower<=row.upper and row.draws>0.99*A["draws"],"interval")
        counts["matched_summaries"]+=1


def verify_devices(counts):
    rows=[]
    for t in TARGETS:
        for tag in ev.groups(t):
            path=ev.path(t,tag)
            meta=read(path.with_suffix(".json"))
            with np.load(path,allow_pickle=False) as f:
                gpu=f["cuda"]
                fold=f["fold"]
                check(len(gpu)==meta["n"] and np.isin(gpu,[0,1]).all(),"device assignments")
                check(meta["prepass_n"]-meta["n"]==meta["recovered_on_replay"],"replay denominator")
                check(len(meta.get("removed_ids",[]))==meta["recovered_on_replay"],"replay ids")
                check(not np.isin(f["ids"],meta.get("removed_ids",[])).any(),"removed")
            counts["archived_gpu"]+=int(gpu.sum())
            counts["archived_cpu"]+=len(gpu)-int(gpu.sum())
            counts["prepass_differences"]+=meta["prediction_disagreement"] or 0
            counts["correct_on_replay"]+=meta["recovered_on_replay"]
            rows.append(dict(target=t,tag=tag,n=len(gpu),cuda=int(gpu.sum()),main=int((fold>0).sum()),
                           main_cuda=int(gpu[fold>0].sum()),prepass=meta["prepass_n"],
                           differences=meta["prediction_disagreement"],recovered=meta["recovered_on_replay"]))
    from metrics074 import save
    save("devices",rows)


def verify_explanations(counts):
    records=load("pair_alarms")
    for target in TARGETS:
        cfg=read(cal.DEST/target/"thresholds.json")
        own,swap=("V","R") if target=="vgg19" else ("R","V")
        selected=records[(records.target==target)&(records.scope=="confirm")&
                         (records.kind=="joint")&(records.rule=="fixed")&(records.seed==SEEDS[0])]
        selected=selected.set_index(["tag","subset"],verify_integrity=True)
        def alarms(g,k):
            return g[k]>np.take([cfg["limits"][f]["fixed"][k] for f in ("pilot","2","1")],g["fold"])
        for tag in S["conditions"]:
            v=pool(ev.path(target,tag))
            main=v["fold"]>0
            hits=[alarms(v,x+"_joint") for x in (own,swap)]
            wrong=(v[own+"_after"]!=v["label"])&(v[swap+"_after"]!=v["label"])
            for subset,mask in [("all",main),("unrepaired_both",main&wrong)]:
                old=selected.loc[(tag,subset)]
                bins=np.bincount((2*hits[0]+hits[1])[mask],minlength=4)
                check(old.n==mask.sum() and old.neither==bins[0] and old.swapped_only==bins[1]
                       and old.own_only==bins[2] and old.both==bins[3],"agreement")
                counts["agreement_rows"]+=1


def verify_amplitudes(counts):
    # 独立对照开发图的端点和每幅图的等幅约束，不重跑模型。
    import yaml
    from base074 import HERE
    cfg=yaml.safe_load((HERE/"amplitude.yaml").read_text(encoding="utf-8"))
    meta=read(OUT/"amplitude"/"checks.json")
    check(meta["device"]=="cuda" and meta["training"]==cfg["training_sha"] and
          meta["code"]==signatures("amplitude.yaml","amplitude074.py"),"amplitude record")
    df=load("amplitude").set_index(["target","seed","group","fraction","probe"],verify_integrity=True)
    expected=0
    for i,seed in enumerate(SEEDS):
        f=OUT/"amplitude"/(str(seed)+".npz")
        check(digest(f)==meta["archives"][i],"amplitude archive")
        with np.load(f,allow_pickle=False) as data:
            z=dict(data)
        for t in TARGETS:
            base=pool(cal.path(t,"dev"))
            np.testing.assert_array_equal(z["scene"],base["scene"])
            own="V" if t=="vgg19" else "R"
            for k in cfg["probes"]:
                key=k+("2" if i else "")
                np.testing.assert_allclose(z[t+"_endpoint_"+k],base[key+"_response"],rtol=3.e-4,atol=2.e-7)
                np.testing.assert_allclose(z["motion_endpoint_"+k],base[key+"_move"],rtol=2.e-5,atol=2.e-7)
            sets=[("endpoint",cfg["probes"]),*zip(cfg["labels"],cfg["sets"],strict=True)]
            for group,keys in sets:
                minimum=np.min([z["motion_endpoint_"+k] for k in keys],axis=0)
                for scale in ([1.] if group=="endpoint" else cfg["lengths"]):
                    stem=group+"_" if group=="endpoint" else group+"_"+str(scale)+"_"
                    response=z[t+"_"+stem+own]
                    for key in keys:
                        distance=z["motion_"+stem+key]
                        if group!="endpoint":
                            np.testing.assert_allclose(distance,scale*minimum,rtol=2.e-6,atol=2.e-7)
                        value=z[t+"_"+stem+key]
                        row=df.loc[t,seed,group,scale,key]
                        check(row.n==len(value)==cfg["images"] and row.n_scene==len(set(z["scene"])) and
                              row.larger==int((value>response).sum()) and row.lower<=row.upper,"path sizes")
                        np.testing.assert_allclose([row["move"],row.response,row.median_ratio],
                                [np.median(distance),np.median(value),np.median(value/response)],rtol=1.e-8)
                        expected+=1
    check(expected==len(df),"path coverage")
    counts["aligned_amplitude"]=expected


def verify_post_reflection(counts):
    post=load("after_reflection")
    motion=load("motion")
    motion=motion[motion.scope=="confirm"][["target","tag","probe","after_wrong","flips","n"]]
    merged=post.merge(motion,on=["target","tag","probe","n"],validate="many_to_one")
    check(len(post)==len(merged)==2*2*20*7,"post reflection")
    check((merged.n==merged.unchanged+merged.flips).all() and
          (merged.after_wrong==merged.still_wrong).all(),"post categories")
    raw=load("detail")
    raw=raw[raw.scope=="confirm"].set_index(["target","tag","rule","method"])
    limits={}
    for target in TARGETS:
        clean=pool(cal.path(target,"normal"))
        for key in post.probe.unique():
            name=key+"_joint"
            scores=clean[name][clean["fold"]>0]
            limits[target,name]=sorted(scores)[-int(len(scores)*S["main_alpha"])-1]
    for (target,tag),records in post.groupby(["target","tag"]):
        v=pool(ev.path(target,tag))
        mask=v["fold"]>0
        q=read(cal.DEST/target/"thresholds.json")
        for row in records.itertuples():
            pred=v[row.probe+"_after"]
            name=row.probe+"_joint"
            old=raw.loc[target,tag,row.rule,name]
            check(old.hit==row.hit and old.n==row.n,"post denominator")
            if row.rule=="fixed":
                limit=np.take([q["limits"][f]["fixed"][name] for f in ("pilot","2","1")],v["fold"])
            else:
                limit=limits[target,name]
            hit=mask&(v[name]>limit)
            check(int(hit.sum())==row.hit and int((hit&(pred==v["label"])).sum())==row.hit-row.still_hit
                  and int((hit&(pred!=v["pred"])).sum())==row.hit-row.unchanged_hit,"post counts")
    counts["post_reflection"]=len(post)


def verify_context(counts):
    src=load("input_counts")
    ext=load("vehicle_counts")
    d=load("detail")
    c=load("controls")
    for target in TARGETS:
        direct=d[(d.target==target)&(d.rule=="fixed")&(d.scope=="confirm")&(d.method=="R_joint")]
        key=src[src.target==target].merge(direct,on=["target","tag"],validate="one_to_one")
        check(len(key)==20 and (key.n==key.target_success).all(),"denominator on transfer")
        check((key.target_success<=key.eligible).all() and (key.eligible<=key.original_success).all(),"success")
        for method in ext.method.unique():
            rows=ext[(ext.target==target)&(ext.group=="external")&(ext.method==method)]
            control=c[(c.target==target)&(c.rule=="fixed")&(c.scope=="confirm")&
                      (c.method==method)&(c.group=="external")].set_index("subset")
            for cl,i in (("BMP2",1),("T72",7)):
                v=rows[rows.class_name==cl]
                group=v[v.serial=="all"].iloc[0]
                split=v[v.serial!="all"]
                for name in ("n","alarm","correct_alarm","wrong_alarm","wrong"):
                    check(group[name]==split[name].sum(),"serial totals")
                base=control.loc["class_"+str(i)]
                check(group.n==base.n and group.alarm==base.alarm,"external total")
            all_rows=rows[rows.serial=="all"]
            check(all_rows.correct_alarm.sum()==control.loc["correct"].alarm and
                  all_rows.wrong_alarm.sum()==control.loc["wrong"].alarm,"external wrong")
    counts["individual_vehicle_stats"]=len(ext)
    counts["condition_denominators"]=len(src)


def run():
    lock=ev.complete()
    counts=Counter()
    for target in TARGETS:
        verify_metrics(target,counts)
    counts["interval_rows"]=verify_ci()
    verify_matched(counts)
    verify_devices(counts)
    verify_explanations(counts)
    verify_post_reflection(counts)
    verify_context(counts)
    check(read(REPORT/"input_checks.json")["evaluation"]==lock,"input scope")
    check(read(REPORT/"matched.json")["evaluation"]==lock,"matched archive")
    explained=read(REPORT/"response_factors.json")
    check(explained["evaluation"]==lock,"response factors")
    factors=load("response_factors")
    check(explained["n"]==len(factors)==sum(len(ev.groups(t))-1 for t in TARGETS)*4,"factor count")
    check(len(factors)==192 and not factors.tag.str.startswith("q8__").any(),"deferred groups")
    counts["deferred_groups"]=len(ev.POSTPONED)*len(TARGETS)
    counts["evaluated_groups"]=sum(len(ev.groups(t)) for t in TARGETS)
    np.testing.assert_allclose(factors.length2_geometric_ratio*factors.weight_geometric_ratio,
                                factors.change_geometric_ratio,rtol=1e-8)
    counts["factor_rows"]=len(factors)
    check(read(REPORT/"boundary.json")["evaluation"]==lock,"bounds")
    ref=read(REPORT/"double.json")
    check(ref["evaluation"]==lock and ref["device"]=="cuda","double precision records")
    counts["double_replay_device_changes"]=ref["changed_on_gpu"]
    bounds=load("boundary")
    fixed=bounds[(bounds.kind=="joint")&(bounds.rule=="fixed")]
    check(ref["n"]==sum(read(ev.path(t,k).with_suffix(".json"))["recovered_on_replay"]
                        for t in TARGETS for k in S["conditions"]),"numerical boundary")
    if ref["n"]:
        hi=load("boundary_double")
        main=hi[hi.fold>0]
        check(len(hi)==ref["n"] and len(main)==fixed.excluded.sum(),"boundary ids")
        check((hi.single==hi.label).all() and (hi.old!=hi.label).all(),"changed predictions")
        counts["main_direct_recovered"]=len(main)
        counts["main_direct_double_correct"]=int((main["double"]==main.label).sum())
    gpu=read(REPORT/"gpu_normal.json")
    df=load("gpu_normal")
    check(gpu["frozen"]==read(ev.LOCK)["frozen"] and gpu["n"]==sum(S["fold_n"]) and
          gpu["ref"]==digest(cal.path("resnet18","normal")) and gpu["device"]=="cuda","GPU normal replay")
    normal=load("summary")
    table=normal[(normal.target=="resnet18")&(normal.scope=="confirm")].set_index(["method","rule"])
    for row in df.itertuples():
        for rule in ("fixed","strict","source","source_strict"):
            check(getattr(row,rule+"_cpu")==table.loc[(row.method,rule),"normal_fp"],"original denominator")
    check(len(df)==len(COLUMNS) and df.fixed_delta.sum()==gpu["changed_alarms_main_fixed"],"GPU recheck")
    rates=load("gpu_metrics")
    reference=load("detail")
    reference=reference[(reference.target=="resnet18")&(reference.scope=="confirm")&(reference.rule=="same_fp")]
    # detail.new_hit 是此前正常底图没有报警的检出，和 gpu_metrics.new_hit 的含义不同。
    keys=["tag","method","target","n"]
    pair=reference[keys+["hit","auc"]].merge(rates,on=keys,validate="one_to_one")
    check(gpu["evaluation"]==lock and len(pair)==len(rates)==len(reference)==20*len(COLUMNS),"GPU references")
    check((pair.hit==pair.old_hit).all() and (pair.old_fp<=81).all() and (pair.new_fp<=81).all(),"GPU counts")
    check((abs(pair.old_hit-pair.new_hit)==pair.changed).all(),"same scores, two thresholds")
    np.testing.assert_allclose(pair.auc,pair.old_auc,rtol=0,atol=1.e-12)
    counts["gpu_metric_pairs"]=len(pair)
    counts["gpu_same_fp_alert_changes"]=int(pair.changed.sum())
    counts["gpu_auc_delta_max"]=float(abs(pair.old_auc-pair.new_auc).max())
    check(pair.changed.sum()==gpu["same_fp_changes"] and
          abs(counts["gpu_auc_delta_max"]-gpu["auc_delta_max"])<1.e-12,"GPU delta verification")
    counts["gpu_normal_images"]=gpu["n"]
    counts["gpu_normal_predictions_changed"]=gpu["prediction_changes"]
    counts["gpu_normal_alerts_changed"]=gpu["changed_alarms_main_fixed"]
    from gpu074 import verify, RECORD
    done=read(ev.DONE)
    check(done["gpu_stage"]==digest(RECORD) and done["gpu_new_observations"]==verify(),"new GPU batches")
    counts["new_gpu_only"]=done["gpu_new_observations"]
    q=read(REPORT/"numerical_audit.json")
    r=read(REPORT/"replay.json")
    check(q["evaluation"]==lock==r["evaluation"]==read(REPORT/"binding.json")["evaluation"],"archive")
    counts["numerical_scores"]=sum(v["values"] for v in q["targets"].values())
    check(r["device"]=="cuda" and r["n"]==S["verification_per_tag"]*sum(1+len(ev.groups(t)) for t in TARGETS),
          "GPU review scope")
    counts["cross_device_n"]=r["cross_device_n"]
    counts["cross_device_alarm_changes"]=r["cross_device_alarm_changes"]
    counts["cross_device_pred_changes"]=r["cross_device_pred_changes"]
    counts["one_image"]=r["n"]
    counts["single_alert_changes"]=r["changed_alarms"]
    counts["single_prediction_changes"]=r["changed_predictions"]
    counts["pilot_alarms"]=int(load("pilot_audit")["changed"].sum())
    verify_amplitudes(counts)
    files={f.name:digest(f) for f in REPORT.iterdir()
           if f.suffix in (".json",".csv") and f.name!="checks.json"}
    info=dict(code=signatures("audit074.py","metrics074.py","analyze074.py","intervals074.py","matched074.py",
                              "device_check074.py","explain074.py","boundary074.py","double074.py","scope.yaml","scope074.py",
                              "gpu074.py","gpu.yaml","gpu_double074.py","context074.py","numeric074.py",
                              "replay074.py","amplitude074.py","amplitude.yaml"),
              at=stamp(),evaluation=lock,results=files,counts=dict(counts))
    write(REPORT/"checks.json",info)
    print(stamp(),dict(counts),flush=True)


if __name__=="__main__":
    run()
