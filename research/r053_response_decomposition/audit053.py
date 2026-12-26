"""Independent post-score checks. Never update the frozen r052 verification file."""
import argparse
from math import ceil, floor
import subprocess

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common053 import (P,R,M,B,ROOT,HERE,OUT,data,require,fingerprint,TAGS,read,csv,
                       Dataset,K,inputs,archive,verify,identity)
from report053 import (KEYS, RULES, H, ct, ORD, C, BASE, MATCH, records)
from confirm053 import path, source, ROLES, EXTRA, positions, historical
import observe053 as obs
import matched053 as noise
import occupancy053 as occ
import late053 as late
import audit_errors053 as errors

same=np.testing.assert_array_equal
close=np.testing.assert_allclose


def bound(x,alpha):
    return np.sort(x)[ceil((len(x)+1)*(1-alpha))-1]


def roc(p,n):
    return roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))],np.r_[p,n])


def direct(a,k,s,strict=False):
    v=s.loc[k]
    if k in RULES:
        require(not strict,"binary thresholds")
        return (a[BASE]>v.threshold)|(-a["gap"]<v.max_gap)
    return a[k]>(v.threshold1 if strict else v.threshold)


def readout(a):
    """Explicitly form the winner-minus-other Gram, avoiding the matrix operator in scoring."""
    z=a["z"].astype(float)
    win=z.argmax(1)
    i=np.arange(len(z))
    diff=z[i,win,None]-z
    scale=1/(-np.expm1(-np.maximum(diff,ct.Q["minimum_separation"])))
    scale[i,win]=0.
    g=a["projected"]
    d=g[i,win,:]
    delta=g+g[i,win,win][:,None,None]-d[:,:,None]-d[:,None,:]
    mat=delta*scale[:,None,:]*scale[:,:,None]
    def centered(x):
        return np.diagonal(x-x.mean(2,keepdims=True),axis1=1,axis2=2).sum(1)
    denom=centered(a["gram"])
    close(centered(mat)/denom,a["relative"],atol=1.e-11,rtol=1.e-8)
    close(centered(g)/denom,a["centered"],atol=1.e-11,rtol=1.e-8)
    close(np.trace(g,axis1=1,axis2=2)/np.trace(a["gram"],axis1=1,axis2=2),
          a[BASE],atol=1.e-12,rtol=2.e-5)
    close(-np.sort(diff,axis=1)[:,1],a["gap"],rtol=1.e-7,atol=1.e-12)
    same(a["pred"],win)


def verify_full(items,images):
    normal=data.clean("normal") if images else None
    source_meta={}
    for tag in ROLES+EXTRA:
        a=items[tag]
        md=data.read(path(tag).with_suffix(".json"))
        verify_n=C["n"].get(tag,C["n"].get(tag.removeprefix("q8_"),C["n"]["normal"]))
        require(verify_n==md["n"]==len(a["ids"])==md["new"]+md["reused"],tag+" size")
        readout(a)
        if tag in ROLES:
            previous=historical(tag)
            for k,b in previous.items():
                same(a[k],b)
            panel=ct.load("held",tag)
            ix=positions(a["ids"],panel["ids"])
            require(len(ix)==md["reused"]==a["sampled"].sum() and a["sampled"][ix].all(),tag)
            for k,b in panel.items():
                same(a[k][ix],b)
        if images:
            x,old=source(tag,normal)
            require(fingerprint(x)==md["images"],tag+" images")
            for k,b in old.items():
                same(a[k],b)
            del x
        changed=a["historical_pred"]!=a["pred"]
        require(changed.sum()==md["changed"] and (changed&a["success"]).sum()==md["changed_success"],tag)
        source_meta[tag]={k:md[k] for k in ("images","n","reused","changed","changed_success","peak_C","sha256")}
    seen={r["target_serial"] for r in data.records()["fit"]}
    require(not seen&set(items["external"]["serial"]),"training contains external serial")
    return source_meta


def check_cases(items):
    n=items["normal"]
    cal=items["calibration"]
    report=csv("complete/summary").set_index("method")
    cases=csv("complete/cells")
    q=csv("complete/quantization")
    require(set(report.index)==set(KEYS+RULES) and report.index.is_unique,"method list")
    for key in KEYS+RULES:
        row=report.loc[key]
        if key in RULES:
            main=M["fpr"][0]
            b={"fixed":None,"equal":main/2,"small":ct.Q["small_tail"]}[key]
            t=bound(cal[BASE],main-(b or 0.))
            g=MATCH["small"] if b is None else -bound(cal["gap"],b)
            close([row.threshold,row.max_gap],[t,g],rtol=1.e-11)
            require(np.isnan(row.auc) and np.isnan(row.tpr1),"binary-only output")
        else:
            close([row.threshold,row.threshold1],[bound(cal[key],p) for p in M["fpr"]],rtol=1.e-11)
        rates=[]
        ranks=[]
        one=[]
        same_pred=[]
        nsuccess,hits=0,0
        for tag in TAGS:
            a=items[tag]
            ix=positions(n["ids"],a["ids"])
            ok=a["success"]
            good=n["pred"][ix]==a["label"]
            retained=good&(a["pred"]!=a["label"])&ok
            before=direct(n,key,report)[ix]
            after=direct(a,key,report)
            group=cases[(cases.method==key)&(cases.tag==tag)].set_index("status")
            close(group.loc["success","normal"],before.mean())
            for status,mask in (("success",ok),("still_wrong",retained),
                                ("remaining",ok&~a["sampled"]),
                                ("small_gap",ok&(-a["gap"]<MATCH["small"])),
                                ("other_gap",ok&(-a["gap"]>=MATCH["small"])),
                                ("high",ok&(a["maxprob"]>=MATCH["confidence"])),
                                ("both_correct",(n["historical_pred"][ix]==a["label"])&
                                                (a["historical_pred"]==a["label"]))):
                z=group.loc[status]
                close([z.negative_n,z.n,z.hits,z.before,z.new,z.lost],
                      [len(ix),mask.sum(),after[mask].sum(),before[mask].sum(),
                       (after&~before&mask).sum(),(before&~after&mask).sum()])
                if mask.any():
                    close(z.rate,after[mask].mean())
            nsuccess+=int(ok.sum())
            hits+=int(after[ok].sum())
            rates.append(after[ok].mean())
            same_pred.append(after[retained].mean())
            if key not in RULES:
                ranks.append(roc(a[key][ok],n[key][ix]))
                close(ranks[-1],group.loc["success","auc"],rtol=1.e-11,atol=1.e-12)
                one.append(direct(a,key,report,True)[ok].mean())
            if tag in H["quantized"]:
                b=items["q8_"+tag]
                if key not in b and key not in RULES:
                    continue
                flags=direct(b,key,report)
                keep=retained&(b["pred"]!=b["label"])
                rows=q[(q.method==key)&(q.tag==tag)].set_index("subset")
                for name,u in [("historical",ok),("common",keep),("restored",retained&~keep)]:
                    r=rows.loc[name]
                    close([r.success,r.kept,r.n,r.before,r.after,r.lost,r.extra],
                          [ok.sum(),retained.sum(),u.sum(),after[u].sum(),flags[u].sum(),
                           (after&~flags&u).sum(),(flags&~after&u).sum()])
        close([row.tpr,row.six,row.cw,row.deepfool,row.kept,row.success,row.hits],
              [np.mean(rates),np.mean(rates[:6]),*rates[-2:],np.mean(same_pred),nsuccess,hits])
        if key not in RULES:
            close([row.auc,row.tpr1,row.auc_six],[np.mean(ranks),np.mean(one),np.mean(ranks[:6])],rtol=1.e-11)
    return dict(cells=len(cases),quantization=len(q),methods=len(report))


def control_checks(items):
    s=csv("complete/summary").set_index("method")
    labels=np.array(data.manifest()["class_names"])
    controls=csv("complete/controls")
    for r in controls.itertuples():
        a=items[r.tag]
        pred=a["pred"]==a["label"]
        mask={"all":np.ones_like(pred),"correct":pred,"wrong":~pred}[r.outcome]
        if r.group=="remaining":
            mask=mask&~a["sampled"]
        elif r.group.startswith("serial_"):
            mask=mask&(a["serial"]==r.group[7:])
        elif r.group!="all":
            mask=mask&(labels[a["label"]]==r.group)
        h=direct(a,r.method,s)
        require(r.n==mask.sum() and r.hits==h[mask].sum() and
                r.scenes==len(set(a["scene"][mask])),"controls")
        if r.method not in RULES:
            require(r.hits1==direct(a,r.method,s,True)[mask].sum(),"strict controls")
        if r.group==r.outcome=="all":
            close(s.loc[r.method,r.tag],r.hits/r.n)
    compare=csv("complete/increment")
    for r in compare.itertuples():
        a=items[r.tag]
        sel=a["success"] if r.tag in TAGS else np.ones_like(a["success"])
        pred=direct(a,r.method,s)
        ref=direct(a,r.reference,s)
        add=sel&pred&~ref
        same([r.n,r.hits,r.ref,r.both,r.extra,r.lost,r.extra_small,r.extra_high],
             [sel.sum(),pred[sel].sum(),ref[sel].sum(),(pred&ref&sel).sum(),add.sum(),
              (sel&ref&~pred).sum(),(-a["gap"][add]<MATCH["small"]).sum(),
              (a["maxprob"][add]>=MATCH["confidence"]).sum()])
    return dict(controls=len(controls),overlaps=len(compare))


def panels_and_limits(items):
    old_scenes={}
    counts={}
    for split in ("screen","held"):
        d=ct.fill(inputs(split),split,False)
        f=csv("contrast/"+split+"_summary").set_index("method")
        old_scenes[split]=set(d["normal"]["scene"])
        for k,v in f.iterrows():
            p=bound(d["calibration"][k],M["fpr"][0])
            values=[d[t][k][d[t]["success"]] for t in TAGS]
            cuts=[np.sort(d[t][k])[::-1][floor(M["fpr"][0]*len(d[t][k]))] for t in ORD]
            close([v.threshold,v.avg,v.scan_threshold,v.auc,v.same_four],
                  [p,np.mean([(x>p).mean() for x in values]),max(cuts),
                   np.mean([roc(x,d["normal"][k]) for x in values]),
                   np.mean([(x>max(cuts)).mean() for x in values])],rtol=1.e-11)
        if split=="screen":
            screen=f
        counts[split]=int(sum(d[t]["success"].sum() for t in TAGS))
    require(not old_scenes["screen"] & set(items["normal"]["scene"]),"split overlap")
    require(not old_scenes["screen"] & set(items["calibration"]["scene"]),"screen vs calibration")
    require(old_scenes["held"]<=set(items["normal"]["scene"]),"not from same fold")
    rows=csv("complete/thresholds")
    for r in rows.itertuples():
        k=r.method
        if r.rule=="screen_transfer":
            p=screen.loc[k,"scan_threshold"]
        else:
            groups=ORD if r.rule=="all_four" else ["normal"]
            p=max(np.sort(items[t][k])[::-1][floor(M["fpr"][0]*len(items[t][k]))] for t in groups)
        hits=[(items[t][k][items[t]["success"]]>p).mean() for t in TAGS]
        close([r.threshold,r.average,r.six,r.worst],
              [p,np.mean(hits),np.mean(hits[:6]),max((items[t][k]>p).mean() for t in ORD)],rtol=1.e-11)
    return dict(threshold_rows=len(rows),subsamples=counts)


def verify_mechanism():
    scores=csv("decomposition").query("subset=='main'").set_index("tag")
    base=read("screen")
    for t in obs.PAIR:
        a=read("screen",t)
        ok=a["success"] if t in TAGS else np.ones_like(a["success"])
        d=obs.load_pair(t)
        v=np.log(a[BASE]/base[BASE])
        close(d["share_delta"],v,rtol=1.e-5,atol=2.e-6)
        close(d["layer_delta"].sum(1),d["share_delta"],rtol=1.e-8,atol=1.e-9)
        close(d["share_forward"]+d["share_downstream"],d["share_delta"],atol=1.e-10)
        r=scores.loc[t]
        close([r.n,r.change,r.forward_factor*r.downstream_factor,r.selected/r.total],
              [ok.sum(),*[np.exp(v[ok].mean())]*3],rtol=1.e-6)
        if r.delta>0:
            close(r.fraction_late,d["layer_delta"][ok,-2:].sum()/d["share_delta"][ok].sum())
    rows=csv("matched/summary")
    p=bound(read("calibration")[BASE],M["fpr"][0])
    reader=Dataset("screen")
    source,ctx=reader.get("normal")
    rng=np.random.default_rng(B["seed"])
    pick=rng.permutation(len(source))[:B["sub_sample"]]
    chips=source[pick]
    for t in B["roles"]:
        # The matched-control writer used "base" for the digest of the 64 source chips.
        # Reconstruct each input and verify the commit via the pinned protocol and raw panel.
        altered,other=reader.get(t)
        same(ctx["ids"],other["ids"])
        changed=altered[pick]
        ctrl=noise.randomized(chips,changed-chips,rng)
        expected=dict(noise.binding(t),base=fingerprint(chips),altered=fingerprint(changed),
                      controls={k:fingerprint(v) for k,v in ctrl.items()})
        a=data.read_pack(noise.path(t),expected)
        raw=read("screen",t)
        take=a["panel_index"]
        same(pick,take)
        same(ctx["ids"][take],a["ids"])
        same(a["success"],raw["success"][take])
        same(a["observed"],raw[BASE][take])
        same(a["base"],base[BASE][take])
        for r in rows[rows.tag==t].itertuples():
            use=a["success"] if r.subset=="success" else np.ones_like(a["success"])
            close([r.alarm,r.noise_alarm,r.n],
                  [(a["observed"][use]>p).sum(),(a[r.kind][use]>p).sum(),use.sum()])
            close(a[r.kind+"_rms"],a["displacement"],atol=1.e-8,rtol=B["rms_tol"])
    return dict(factor_pairs=len(scores),noise_controls=len(rows))


def all_packages():
    # Recheck each stored source hash and file identity, including unsuccessful pilot studies.
    n=0
    peak=0
    for path0 in OUT.rglob("*.npz"):
        meta=data.read(path0.with_suffix(".json"))
        data.checked(path0,meta["sha256"])
        for k,sha in meta["source"].items():
            data.checked(HERE/k,sha)
        require(meta["weight"]==P["weight"] and meta["basis"]==P["basis"],str(path0))
        if path0.parent==OUT/"matched":
            require(path0.stem in B["roles"] and meta["source"]==noise.binding(path0.stem)["source"],
                    "unverified matched control")
        else:
            require(meta["base"]==P["base_commit"],str(path0))
        peak=max(peak,meta.get("peak_C",0))
        n+=1
    config,binding=data.inventory(P["model"])
    data.checked(ROOT/config["checkpoint"],P["weight"])
    require(binding["checkpoint_sha256"]==verify["weight"],"model identity")
    for file,sha in verify["products"].items():
        if file.startswith("coverage/") and file.endswith(".npz"):
            data.checked(archive/file,sha)
    return dict(packs=n,temperature=peak)


def verify_pilots():
    import rivals053 as rv
    import angles053 as angles
    from pilot053 import simple
    import late_report053 as lr
    d=rv.joined("screen")
    lr.extend(d,"screen")
    model=data.read_pack(occ.BASE,dict(identity(*occ.FILES),training=data.digest(occ.packfile("fit","normal"))))
    for tag,a in d.items():
        s,t=("calibration","normal") if tag=="calibration" else ("screen",tag)
        raw=ct.load(s,t)
        val,sp,ratio,err=angles.spectrum(raw["gram"],raw["projected"],raw["shuffled"])
        a.update(val)
        a.update(simple(a))
        feat=occ.load(s,t)
        same(feat["k"],late.load(s,t)["b_gate"]*occ.A["locations"])
        a.update(occ.score(feat,model))
        win=a["pred"]
        cost=a["cost"]
        own=cost[np.arange(len(win)),win]
        close(own,a["predicted"],rtol=1.e-7)
        close(own/a["pooled_energy"],a["preference"],rtol=1.e-7)
        compare=np.min(np.where(np.eye(K["classes"],dtype=bool)[win],np.inf,cost),axis=1)
        close(own/compare,a["rival_ratio"])
    name_list=["pilot","late/screen","occupancy/screen","angles/screen","conditional/screen","rivals/screen"]
    n=0
    for label in name_list:
        rows=csv(label)
        for z in rows.itertuples():
            k=z.method
            v=bound(d["calibration"][k],M["fpr"][0])
            obs_scores=[d[t][k][d[t]["success"]] for t in TAGS]
            rates=[(x>v).mean() for x in obs_scores]
            close([z.threshold,z.avg,z.six,z.cw,z.deepfool,z.auc],
                  [v,np.mean(rates),np.mean(rates[:6]),*rates[-2:],
                   np.mean([roc(x,d["normal"][k]) for x in obs_scores])],rtol=1.e-8,atol=1.e-10)
            close([getattr(z,g) for g in ORD],[(d[g][k]>v).mean() for g in ORD])
            n+=1
    ranks=csv("rivals/ranks")
    for r in ranks[ranks.subset=="all"].itertuples():
        a=d[r.tag]
        keep=a["success"] if r.tag in TAGS else np.ones_like(a["success"])
        winner=a["cost"].argmin(1)
        same([r.runner_truth,r.minimum_truth,r.minimum_top],[(a["runner"][keep]==a["label"][keep]).sum(),
             (winner[keep]==a["label"][keep]).sum(),(winner[keep]==a["pred"][keep]).sum()])
    fit=obs.load("fit")
    truth=data.labels("fit")
    same(truth,fit["label"])
    require(not set(fit["scene"])&set(obs.load("dev")["scene"]),"dev overlap")
    return dict(pilot_methods=n,rank_cases=len(ranks),train=len(truth))


def natural_cases(items):
    """Independent AUROC and class/scene comparisons using the reported positive lists."""
    from natural053 import SPEC
    from itertools import product
    detail = csv("errors/natural")
    macro = csv("errors/natural_macro")
    keys = ["reference", "method", "match"]
    expected = set(product(SPEC["references"], SPEC["methods"], SPEC["matches"]))
    require(len(macro) == len(expected) and set(map(tuple, macro[keys].values)) == expected,
            "natural summary coverage")
    grouped = detail.groupby(keys)
    require(set(grouped.groups) == expected, "natural group coverage")
    for r in macro.itertuples():
        rows = grouped.get_group((r.reference, r.method, r.match))
        same(sorted(rows.tag), sorted(TAGS[:6]))
        same(r.conditions, len(rows))
        close([r.auc, r.equal_case], [rows.auc.mean(), rows.equal_case.mean()])
    for r in detail.itertuples():
        a, u = items[r.tag], items[r.reference]
        # The six saved success masks have no status changes on re-evaluation.
        i = np.flatnonzero(a["success"])
        j = np.flatnonzero(u["pred"] != u["label"])
        require((a["pred"][i] != a["label"][i]).all(), "success drift")
        if r.match == "all":
            close(roc(a[r.method][i], u[r.method][j]), r.auc)
            close(r.auc, r.equal_case)
            same([r.positives, r.negatives, r.pairs], [len(i), len(j), len(i) * len(j)])
        else:
            require(r.match == "confusion_other_scene", "pair rule")
            by_case = []
            used = set()
            for p in i:
                q = j[(u["label"][j] == a["label"][p]) & (u["pred"][j] == a["pred"][p])
                      & (u["scene"][j] != a["scene"][p])]
                if len(q):
                    used.update(q)
                    by_case.append(.5 + .5 * np.sign(a[r.method][p] - u[r.method][q]))
            values = np.concatenate(by_case)
            same([r.positives, r.negatives, r.pairs], [len(by_case), len(used), len(values)])
            close([r.auc, r.equal_case], [values.mean(), np.mean([v.mean() for v in by_case])])
        same([r.n, r.errors], [len(i), len(j)])
    return dict(natural_rows=len(detail), natural_averages=len(macro))


def main(check_images):
    items=records()
    packs=verify_full(items,check_images)
    print("verified fold 2 records",len(packs),flush=True)
    checks={}
    for fn in (check_cases,control_checks,panels_and_limits,natural_cases):
        checks.update(fn(items))
    del items
    print("verified comparisons",checks,flush=True)
    for fn in (errors.check,verify_mechanism,verify_pilots,all_packages):
        checks.update(fn())
        print("checked",fn.__module__,fn.__name__,flush=True)
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,encoding="utf-8").strip()
    sources={p.name:data.digest(p) for p in HERE.iterdir() if p.suffix in (".py",".yaml")}
    products={p.relative_to(OUT).as_posix():data.digest(p) for p in OUT.rglob("*")
              if p.suffix in (".csv",".npz",".png",".json") and
              p.name not in ("verification.json","summary_checks.json")}
    dest="verification.json" if check_images else "summary_checks.json"
    data.write(OUT/dest,dict(checked_from=revision,base=P["base_commit"],weight=P["weight"],
                             dataset=data.manifest()["dataset_version"],manifest=data.P["manifest"],
                             basis=P["basis"],source_verification=data.digest(archive/"verification.json"),
                             sources=sources,products=products,records=packs,checks=checks,
                             full_image_check=check_images))
    print("verified",checks,"outputs",len(products),revision,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--images",action="store_true")
    with threadpool_limits(R["cpu_threads"]):
        main(parser.parse_args().images)
