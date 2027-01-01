"""Offline attribution of the already frozen endpoint scores. No model selection."""
from ablate98 import DEST, OUT, np, save, load_scores
from inputs91 import panels, summary_groups, indices, S
from compare91 import equal_sides

NAMES = dict(raw="raw_end",flow="flow_end")


def stats():
    lock,data = load_scores(DEST)
    names = lock["methods"]
    c = indices(data["normal"]["values"],S["alpha"])
    rows,common,comparisons = [],[],[]
    for kind,end in NAMES.items():
        a,b = names.index(end),names.index(end+"_class")
        p = [1,2] if kind=="flow" else [3,4]
        ix = np.array(p)*4
        details = {}
        for key,pack in data.items():
            x = pack["values"]
            pred = pack["choices"][:,ix]
            s = (pred!=pack["pred"][:,None]).any(1)
            wrong = (pred!=pack["label"][:,None]).all(1)
            hit = x[:,a]>c[a]
            alert = x[:,b]>c[b]
            both = pack["byte_choices"][:,0]!=pack["label"]
            j = names.index("byte_"+end+"_class")
            cosine = pack[kind+"_cos"]
            energy = pack[kind+"_mean_norm"]
            # Fraction of total energy kept after vector averaging, bounded by Jensen.
            fraction = x[:,a]/energy
            assert np.isfinite(fraction).all() and fraction.max()<1.00001 and fraction.min()>=0.
            ratios = np.quantile(cosine,[.1,.5,.9])
            row = dict(kind=kind,group=key,n=len(s),changed=s.sum(),still_wrong=wrong.sum(),
                       still_wrong_tp=(alert&wrong).sum(),constant=(~s).sum(),constant_tp=(alert&~s).sum(),
                       hits=hit.sum(),corrected=alert.sum(),added=(~hit&alert).sum(),lost=(hit&~alert).sum(),
                       added_changed=(~hit&alert&s).sum(),added_true=(~hit&alert&~wrong).sum(),
                       lost_changed=(hit&~alert&s).sum(),common=both.sum(),common_tp=(alert&both).sum(),
                       common_byte_tp=((x[:,j]>c[j])&both).sum(),cos10=ratios[0],cos50=ratios[1],
                       cos90=ratios[2],avg_energy=np.median(energy),retained=np.median(fraction),
                       endpoint=np.median(x[:,a]))
            rows.append(row)
            details[key] = (row,energy,cosine,fraction,x[:,a])
        _,normal,cos0,f0,end0 = details["normal"]
        bank = {}
        for src,tag,group in panels():
            r,energy,cosine,fraction,value = details[group]
            i,j,w = equal_sides(energy[:,None],normal[:,None],20)
            def win(v,base):
                d = v[i,None]-base[j]
                return (((d>0)+.5*(d==0))*w).sum(1)
            bank[src,tag] = (r,np.stack([win(energy,normal),win(cosine,cos0),
                                          win(fraction,f0),win(value,end0)],1))
        for src,group,tags in [(s,t,[t]) for s,t,_ in panels()]+list(summary_groups()):
            rs = [bank[src,t][0] for t in tags]
            matched = np.concatenate([bank[src,t][1] for t in tags])
            counts = ["n","changed","still_wrong","still_wrong_tp","constant","constant_tp","hits",
                      "corrected","added","lost","added_changed","added_true","lost_changed","common",
                      "common_tp","common_byte_tp"]
            base = dict(kind=kind,source=src,conditions=group)
            common.append(dict(**base,**{k:sum(r[k] for r in rs) for k in counts},
                               unrounded=np.mean([r["common_tp"]/r["common"] for r in rs]),
                               rounded=np.mean([r["common_byte_tp"]/r["common"] for r in rs])))
            means = matched.mean(0) if len(matched) else [None]*4
            comparisons.append(dict(**base,n=sum(r["n"] for r in rs),matched=len(matched),
                               **dict(zip(["energy","cosine","fraction","endpoint"],means))))
            if group=="eight":
                print(common[-1],comparisons[-1])
    save(DEST/"endpoints.csv",rows)
    save(DEST/"subsets.csv",common)
    save(DEST/"direction.csv",comparisons)


if __name__ == "__main__":
    stats()
