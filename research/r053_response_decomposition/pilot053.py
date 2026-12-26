"""Screen single-image margins using r052 scores. Treat calibration and retrospective scans separately."""
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import I, M, R, P, TAGS, inputs, scores, require, thresholds, auc, mean, table, cut, keep


def simple(a):
    # Stored gap is runner-up minus winner. No labels or paired inputs are used.
    margin=np.maximum(-a["gap"],M["min_gap"])
    share=a["kernel_margin_flat"]/np.maximum(a["kernel_margin"],M["floor"])
    whole=a["kernel_all_share"]
    return dict(pair_share=share,pair_relative=share/whole,
                weight_instability=np.sqrt(a["kernel_margin_flat"])/margin,
                relative_instability=np.sqrt(share)/margin,
                all_relative_instability=np.sqrt(whole)/margin,
                full_instability=np.sqrt(a["kernel_margin"])/margin)


def inspect(items,keys):
    n,c=items["normal"],items["calibration"]
    for k in keys:
        t,q=thresholds(c,k)
        ob=P["ordinary"]
        bounds={s:cut(items[s][k],M["fpr"][0],False) for s in ob}
        limit=max(bounds.values())
        fp={s:mean(items[s][k]>t) for s in ob}
        pos={s:items[s][k][items[s]["success"]] for s in TAGS}
        hits={s:mean(v>t) for s,v in pos.items()}
        yield dict(method=k,threshold=t,strict=q,scan_threshold=limit,limiting=max(bounds,key=bounds.get),
                   auc=mean([auc(v,n[k]) for v in pos.values()]),avg=mean(list(hits.values())),
                   six=mean([hits[s] for s in TAGS[:6]]),two=mean([hits[s] for s in TAGS[-2:]]),
                   strict_avg=mean([mean(v>q) for v in pos.values()]),
                   same_clean=mean([mean(v>bounds["normal"]) for v in pos.values()]),
                   same_four=mean([mean(v>limit) for v in pos.values()]),
                   worst=max(fp.values()),**fp,**hits)


def screen(items,keys,name,main="kernel_all_share"):
    for tag,a in items.items():
        require(all(np.isfinite(a[k]).all() for k in keys),tag)
    df=table(name,list(inspect(items,keys))).set_index("method")
    ref=df.loc[main]
    passed=((df.avg>=M["min_average"]) & (df.six>=M["min_large"]) &
            (df.two>=ref.two+M["min_small_gain"]) & (df.worst<=M["max_control"]) &
            (df.same_four>=ref.same_four+M["min_same_fpr_gain"]))
    print(name,"passes",df.index[passed].tolist(),flush=True)
    print(df[["auc","avg","six","cw","deepfool","normal","external","gaussian4","speckle",
              "same_four"]].mul(100).round(2).to_string(),flush=True)
    return df,passed


def main():
    d=inputs(I["pilot"])
    for a in d.values():
        a.update(simple(a))
    keys=I["tests"]+["full_instability"]+I["controls"]
    df,_=screen(d,keys,"pilot")
    rows=[]
    for t in I["check_tags"]:
        a=d[t]
        q=scores("screen","q8_"+t)
        q.update(simple(q))
        ok=keep(t,a)&(a["pred"]!=a["label"])&(q["pred"]!=q["label"])
        for k in keys:
            lim=df.loc[k,"threshold"]
            rows.append(dict(tag=t,method=k,success=keep(t,a).sum(),common=ok.sum(),
                             before=(a[k][ok]>lim).sum(),after=(q[k][ok]>lim).sum()))
    table("pilot_quant",rows)


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
