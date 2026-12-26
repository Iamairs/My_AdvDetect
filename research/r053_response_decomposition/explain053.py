"""Summaries for the offline factor swap with paired chips. Never used for scoring."""
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import R,M,K,data,read,keep,table,require,thresholds
from observe053 import PAIR,load_pair


def summary(tag,sub,part,use):
    x=part["share"][:,:,use]
    f=part["share_forward"][use]
    g=part["share_downstream"][use]
    delta=part["share_delta"][use]
    late=part["layer_delta"][use,-2:].sum(1)
    rng=np.random.default_rng(M["seed"])
    w=rng.multinomial(len(delta),np.full(len(delta),1/len(delta)),size=M["bootstrap"])/len(delta)
    ci=np.quantile(np.exp(w@delta),[.025,.975])
    lci=np.quantile(w@late,[.025,.975])
    mean=np.log(x).mean(2)
    factors=np.exp(mean-mean[0,0])
    return dict(tag=tag,subset=sub,n=len(delta),change=factors[1,1],
                lo=ci[0],hi=ci[1],forward_only=factors[1,0],downstream_only=factors[0,1],
                forward_factor=np.exp(f.mean()),downstream_factor=np.exp(g.mean()),
                interaction_factor=np.exp(part["share_interaction"][use].mean()),
                median=np.median(x[1,1]/x[0,0]),delta=delta.mean(),late=late.mean(),
                late_lo=lci[0],late_hi=lci[1],fraction_late=late.mean()/delta.mean() if delta.mean()>0 else np.nan,
                proportion_up=np.mean(delta>0),selected=np.exp(part["selected_delta"][use].mean()),
                total=np.exp(part["total_delta"][use].mean()))


def run():
    layers=[]
    stats=[]
    base=read("screen")
    limit=thresholds(read("calibration"),"kernel_all_share")[0]
    for t in PAIR:
        a=read("screen",t)
        part=load_pair(t)
        np.testing.assert_array_equal(base["ids"],a["ids"])
        np.testing.assert_allclose(part["share"][0,0],base["kernel_all_share"],rtol=1e-5)
        np.testing.assert_allclose(part["share"][1,1],a["kernel_all_share"],rtol=1e-5)
        for name in ("forward","downstream","delta"):
            np.testing.assert_allclose(part["layer_"+name].sum(1),part["share_"+name],atol=1.e-9)
        ok=keep(t,a)
        right=(a["pred"]==a["label"])&(base["pred"]==a["label"])
        for sub,sel in (("main",ok),("all",np.ones(len(ok),bool)),("kept_correct",right),
                        ("missed",ok&(a["kernel_all_share"]<=limit))):
            if sel.sum()<2:
                continue
            stats.append(summary(t,sub,part,sel))
            for i,k in enumerate(K["layers"]):
                vals=[part["layer_"+m][sel,i] for m in ("forward","downstream","delta")]
                layers.append(dict(tag=t,subset=sub,layer=k,n=sel.sum(),forward=vals[0].mean(),
                                   downstream=vals[1].mean(),delta=vals[2].mean(),
                                   up=(vals[2]>0).mean()))
    table("layers",layers)
    df=table("decomposition",stats)
    print(df[df.subset=="main"][["tag","n","change","lo","hi","forward_only","downstream_only",
          "forward_factor","downstream_factor","fraction_late"]].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        run()
