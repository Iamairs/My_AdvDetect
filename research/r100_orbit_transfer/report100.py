"""Read-only evaluation of predeclared scores. Keep each source and receiver separate."""
from collections import defaultdict
from base100 import (P, H, OUT, HERE, TARGETS, np, check, read, write, save, cuts,
                     scope, digest, source)
from evaluate100 import panels, group_key, stamp, recover, load_normal
from report88 import measure, read_groups

DEST = OUT/"对比"
MAIN = ("scaled_3","flow_3","scaled_21","flow_21")
METRICS = ("auc","tpr5","fpr5","tpr","fpr")
CONTROLS = ("ordinary_md","low_margin","scaled_held_3","flow_held_3")


def shared(ds,kind):
    group = {"three":P["joint"][ds]}
    if ds=="mstar":
        group["six"] = P["transfer"][ds]
        if kind=="direct":
            group["eight"] = scope(ds)["conditions"]
    return group


def read_scores(ds,name,kind):
    rec = read(OUT/ds/name/(kind+".json"))
    check(rec["stamp"]==stamp(),"changed replay")
    want = panels(ds,name,kind)
    check(list(rec["groups"])==[group_key(name,s,t) for s,t in want],"groups")
    data = {}
    for src,tag in want:
        row,info = recover(ds,name,src,tag)
        check(info==rec["groups"][group_key(name,src,tag)],"data")
        data.setdefault(src,{})[tag] = row
    return data


def sub(pack,ids):
    ix = np.isin(pack["ids"],list(ids))
    check(int(ix.sum())==len(ids),"subset")
    return {k:v[ix] for k,v in pack.items()}


def flip(p,method):
    if method=="r088":
        view = p["prior_views"][:,1:]
    elif method.startswith(("scaled_","flow_")):
        prefix,_,k = method.rpartition("_")
        m = prefix.split("_")[0]
        v = p[m+"_choices"]
        view = v[:,[0,-1]] if k=="3" else v[:,:1] if k=="one" else v
    else:
        return None
    return (view!=p["pred"][:,None]).any(1)


class Receiver:
    def __init__(self,ds,name,prior=True):
        self.ds,self.name = ds,name
        lock = load_normal(ds,name)
        self.keys = list(lock["methods"])
        self.fixed = np.array(lock["cuts"])
        self.direct = read_scores(ds,name,"direct")[name]
        self.normal = self.direct["normal"]
        self.external = self.direct.get("external")
        if prior:
            # Restrict historical r088 to exactly the same image IDs, even if the replay differs.
            old,methods,fixed,_ = read_groups(ds,name)
            a,b = methods.index("within_md"),methods.index("ordinary_md")
            self.keys.append("r088")
            self.fixed = np.append(self.fixed,fixed[a])
            width = scope(ds)["targets"][name]["width"]
            for tag,p in self.direct.items():
                q = sub(old[tag],p["ids"])
                for k in ("ids","label","scene"):
                    np.testing.assert_array_equal(p[k],q[k])
                np.testing.assert_array_equal(p["pred"],q["views"][:,0])
                np.testing.assert_allclose(p["values"][:,0]/width,q["values"][:,b],rtol=.002,atol=.0002)
                p["prior_views"] = q["views"]
                p["values"] = np.column_stack([p["values"],q["values"][:,a]])
        check(self.keys[:2]==["ordinary_md","low_margin"],"static references")
        self.roc = cuts(self.normal["values"])
        self.n_quiet = self.quiet(self.normal)
        check(np.all((self.normal["values"]>self.roc).mean(0)<=P["score"]["alpha"]),"ROC budget")

    def quiet(self,p):
        return (p["values"][:,:2]<=self.roc[:2]).all(1)

    def index(self,src,m):
        return dict(dataset=self.ds,target=self.name,source=src,method=m)

    def clean(self,tables):
        for tag in ("normal","external"):
            if tag not in self.direct:
                continue
            p = self.direct[tag]
            miss = p["pred"]!=p["label"]
            for j,m in enumerate(self.keys):
                score = p["values"][:,j]
                hit = score>self.fixed[j]
                emp = score>self.roc[j]
                change = flip(p,m)
                tables["clean"].append(dict(**self.index(self.name,m),sample=tag,n=len(hit),
                    scenes=len(np.unique(p["scene"])),fixed=self.fixed[j],roc=self.roc[j],
                    fp=int(hit.sum()),fpr=hit.mean(),fp_roc=int(emp.sum()),errors=int(miss.sum()),
                    error_fp=int(hit[miss].sum()),right_fp=int(hit[~miss].sum()),error_fp_roc=int(emp[miss].sum()),
                    switch=None if change is None else int(change.sum()),
                    switch_fp=None if change is None else int(hit[change].sum()),
                    switch_fp_roc=None if change is None else int(emp[change].sum()),
                    median=np.median(score),q95=np.quantile(score,.95)))

    def score(self,src,tag,p,j):
        neg = self.normal["values"][:,j]
        v = p["values"][:,j]
        n = len(v)
        met = measure(neg,v,self.fixed[j],self.roc[j]) if n else dict.fromkeys(METRICS)
        at5,fixed = v>self.roc[j],v>self.fixed[j]
        quiet = self.quiet(p)
        change = flip(p,self.keys[j])
        return dict(**self.index(src,self.keys[j]),condition=tag,n=n,**met,
               tp5=int(at5.sum()),tp=int(fixed.sum()),
               stable=None if change is None else int((~change).sum()),
               stable_tp5=None if change is None else int(at5[~change].sum()),
               quiet=int(quiet.sum()),quiet_tp5=int(at5[quiet].sum()),
               normal_quiet=int(self.n_quiet.sum()),normal_quiet_fp5=int((neg[self.n_quiet]>self.roc[j]).sum()))

    def summarize(self,data,kind,tables):
        for src,packs in data.items():
            tags = scope(self.ds)["conditions"] if kind=="direct" else P["transfer"][self.ds]
            for j,m in enumerate(self.keys):
                if m=="r088" and kind!="direct":
                    continue
                rows = {tag:self.score(src,tag,packs[tag],j) for tag in tags}
                tables["conditions"].extend(rows.values())
                for panel,which in shared(self.ds,kind).items():
                    parts = [rows[t] for t in which]
                    include = sum(x["n"]>0 for x in parts)
                    def total(k):
                        return sum(x[k] for x in parts) if parts[0][k] is not None else None
                    avg = {k:np.mean([r[k] for r in parts]) if include==len(which) else None for k in METRICS}
                    ext = None if self.external is None else (self.external["values"][:,j]>self.fixed[j]).mean()
                    tables["summary"].append(dict(**self.index(src,m),panel=panel,complete=include==len(which),
                        available=include,n=total("n"),**avg,external=ext,
                        **{k:total(k) for k in ("tp5","tp","stable","stable_tp5","quiet","quiet_tp5")},
                        normal_quiet=parts[0]["normal_quiet"],normal_quiet_fp5=parts[0]["normal_quiet_fp5"]))

    def diagnostics(self,src,packs,tables):
        for tag,p in packs.items():
            if not len(p["ids"]):
                continue
            for m in H["modes"]:
                c = p[m+"_choices"]
                endpoints = c[:,[0,-1]]
                changed = endpoints!=p["pred"][:,None]
                to_true = (endpoints==p["label"][:,None]).any(1)
                i = self.keys.index(m+"_3")
                j = self.keys.index(m+"_held_3")
                k = self.keys.index(m+"_21")
                v = p["values"]
                a,b,d = (v[:,idx]>self.roc[idx] for idx in (i,j,k))
                gain = d & ~a
                late = ~changed.any(1) & (c!=p["pred"][:,None]).any(1)
                med = lambda key:float(np.median(p[m+"_"+key]))
                tables["response"].append(dict(**self.index(src,m),condition=tag,n=len(v),
                    rms=med("rms"),clipped=med("clip"),cos=med("cos"),energy=med("energy"),
                    held=np.median(v[:,j]),corrected=np.median(v[:,i]),switch=changed.any(1).sum(),
                    agreement=(c==p["pred"][:,None]).mean(),fp_or_tp=a.sum(),held_hits=b.sum(),
                    gained_correction=(a & ~b).sum(),lost_correction=(b & ~a).sum(),
                    gained_correction_to_true=(a & ~b & to_true).sum(),
                    gained_more=gain.sum(),lost_more=(a & ~d).sum(),late_changes=late.sum(),
                    gains_late=(gain & late).sum()))

def matched_targets(ds,receivers,tables):
    """Common base IDs under separately created direct inputs at every receiver."""
    for tag in scope(ds)["conditions"]:
        ids = set.intersection(*(set(r.direct[tag]["ids"]) for r in receivers.values()))
        check(ids,"no common base")
        for name,r in receivers.items():
            p = sub(r.direct[tag],ids)
            for m in MAIN+CONTROLS+("r088",):
                row = r.score(name,tag,p,r.keys.index(m))
                tables["matched_targets"].append(row)


def paired_inputs(ds,r,other,packs,tables):
    """Fix the clean image, and either fix the perturbed image or the receiver."""
    for tag,p in packs.items():
        ids = set(p["ids"]) & set(r.direct[tag]["ids"])
        orig = sub(other.direct[tag],ids)
        own = sub(r.direct[tag],ids)
        moved = sub(p,ids)
        for k in ("label","scene","ids"):
            np.testing.assert_array_equal(orig[k],own[k])
            np.testing.assert_array_equal(orig[k],moved[k])
        # An independent check: image-space diagnostics cannot vary across receivers.
        for m in H["modes"]:
            for key in ("rms","clip"):
                np.testing.assert_allclose(orig[m+"_"+key],moved[m+"_"+key],rtol=.001,atol=.0005)
        for m in MAIN+CONTROLS:
            j,k = r.keys.index(m),other.keys.index(m)
            a,b,c = own["values"][:,j],moved["values"][:,j],orig["values"][:,k]
            at5 = (a>r.roc[j],b>r.roc[j],c>other.roc[k])
            tables["paired_inputs"].append(dict(**r.index(other.name,m),condition=tag,n=len(ids),
                available=len(p["ids"]),direct=int(at5[0].sum()),transfer=int(at5[1].sum()),
                on_source=int(at5[2].sum()),gain=int((at5[0] & ~at5[1]).sum()),
                lost=int((~at5[0] & at5[1]).sum())))


def generate(include_transfer=True):
    tables = defaultdict(list)
    sources = {}
    for ds,names in TARGETS.items():
        bank = {name:Receiver(ds,name) for name in names}
        matched_targets(ds,bank,tables)
        normal = next(iter(bank.values())).normal
        for name,r in bank.items():
            for k in ("ids","label","scene"):
                np.testing.assert_array_equal(normal[k],r.normal[k])
            r.clean(tables)
            for kind in (("direct","transfer") if include_transfer else ("direct",)):
                repo = OUT/ds/name/(kind+".json")
                sources[ds+"/"+name+"/"+kind] = digest(repo)
                data = {name:r.direct} if kind=="direct" else read_scores(ds,name,kind)
                r.summarize(data,kind,tables)
                for src,groups in data.items():
                    r.diagnostics(src,groups,tables)
                    if src!=name:
                        paired_inputs(ds,r,bank[src],groups,tables)
                for tag,info in read(repo)["groups"].items():
                    link = info["link"]
                    tables["replay"].append(dict(dataset=ds,target=name,source=link["source"],
                        condition=link["condition"],**{k:info[k] for k in ("source_valid","eligible","n",
                        "replay_prediction_difference","excluded_after_screen","seconds","temperature_peak")}))
            for s in tables["summary"]:
                if (s["dataset"],s["target"],s["source"],s["panel"],s["method"]) in (
                        (ds,name,name,"three",m) for m in MAIN):
                    print(ds,name,s["n"],s["method"],np.round([s[k]*100 for k in
                          ("auc","tpr5","fpr","tpr")],2))
    return tables,sources


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--direct-only",action="store_true")
    preview = cli.parse_args().direct_only
    tables,sources = generate(not preview)
    if not preview:
        for k,rows in tables.items():
            save(DEST/(k+".csv"),rows)
        write(DEST/"report.json",dict(stamp=stamp(),inputs=sources,script=digest(HERE/"report100.py"),
              r088=digest(source.HERE/"report88.py"),tables={k:digest(DEST/(k+".csv")) for k in tables}))
