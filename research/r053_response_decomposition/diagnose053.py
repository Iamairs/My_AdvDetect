"""Post-score case-control diagnostics. Matching is for explanation, never part of inference."""
import numpy as np
from threadpoolctl import threadpool_limits

from report053 import (MATCH, H, R, TAGS, ORD, BASE, PRIMARY, CHECK, alarms, limits,
                       keep, mean, records, table, positions, retained)


def win(x,y):
    return (x>y)+0.5*(x==y)


def comparison(x,y):
    g=np.maximum(-x["gap"],MATCH["min_valid_margin"])
    f=np.maximum(-y["gap"],MATCH["min_valid_margin"])
    mask=(x["scene"][:,None]!=y["scene"])&(x["pred"][:,None]==y["pred"])
    distance=np.abs(g[:,None]-f)
    ratio=np.maximum(g[:,None]/f,f/g[:,None])
    tolerance=mask&(distance<=MATCH["max_gap_difference"])
    close=tolerance&(ratio<=MATCH["relative_max_ratio"])
    # A tight match additionally requires a relative tolerance at small margins.
    return distance,ratio,{"absolute":tolerance,"tight":close}


def matched(items):
    for tag in TAGS:
        a=items[tag]
        ok=a["success"]
        keys=set(MATCH["keys"])|{"scene","pred"}
        x={k:a[k][ok] for k in keys}
        for ref in MATCH["references"]:
            y=items[ref]
            d,r,maps=comparison(x,y)
            for name,valid in maps.items():
                i,j=np.nonzero(valid)
                count=np.bincount(i,minlength=ok.sum())
                valid_n=(count>0).sum()
                if len(i):
                    mass=1./(valid_n*count[i])
                    weights=np.bincount(j,weights=mass)
                    size=1./(weights@weights)
                    np.testing.assert_allclose(weights.sum(),1.)
                else:
                    mass=np.empty(0)
                    size=0.
                for key in MATCH["keys"]:
                    w=win(x[key][i],y[key][j])
                    yield dict(tag=tag,method=key,reference=ref,rule=name,success=ok.sum(),
                               matched=valid_n,controls=len(np.unique(j)),effective_controls=size,
                               pairs=len(i),max_reuse=np.bincount(j).max() if len(j) else 0,
                               mean_difference=mean(d[i,j]),mean_ratio=mean(r[i,j]),
                               win=w@mass if len(i) else np.nan)


def profiles(items):
    lim={k:limits(items["calibration"],k) for k in CHECK}
    for tag in [*ORD,*TAGS,"calibration",*H["extra_controls"]]:
        a=items[tag]
        g=-a["gap"]
        ok=keep(tag,a)
        low=g<MATCH["small"]
        high=a["maxprob"]>=MATCH["confidence"]
        for name,sel in (("all",ok),("small",ok&low),("other",ok&~low),("high",ok&high)):
            for k,v in lim.items():
                h=alarms(a,k,v)[0]
                wrong=a["label"]!=a["pred"]
                yield dict(tag=tag,method=k,subset=name,n=sel.sum(),hits=(h&sel).sum(),
                           rate=mean(h[sel]),wrong=(wrong&sel).sum(),wrong_hits=(h&wrong&sel).sum(),
                           correct_hits=(h&~wrong&sel).sum(),equal=(sel&(g==0)).sum(),
                           median=np.median(g[sel]) if sel.any() else np.nan,
                           q10=np.quantile(g[sel],.10) if sel.any() else np.nan,
                           q90=np.quantile(g[sel],.90) if sel.any() else np.nan)


def shifts(items):
    """Near-ties can alter the archived predictions. Do not label the cause of the disagreement."""
    n=items["normal"]
    for tag in [*TAGS,*["q8_"+s for s in H["quantized"]]]:
        a=items[tag]
        ix=positions(n["ids"],a["ids"])
        changed=a["historical_pred"]!=a["pred"]
        ok=a["success"]
        flip=a["pred"]!=a["label"]
        for subset,sel in (("all",np.ones_like(ok)),("historical_success",ok),("different",changed)):
            use=sel&changed
            yield dict(tag=tag,subset=subset,n=sel.sum(),changed=use.sum(),
                       wrong=(sel&flip).sum(),kept=(sel&retained(n,a,ix)).sum(),
                       median_changed=np.median(-a["gap"][use]) if use.any() else np.nan,
                       max_changed=np.max(-a["gap"][use]) if use.any() else np.nan,
                       max_all=np.max(-a["gap"][sel]) if sel.any() else np.nan)


def main():
    items=records()
    table("complete/shifts",list(shifts(items)))
    p=table("complete/margins",list(profiles(items)))
    s=table("complete/matched",list(matched(items)))
    f=s[(s.tag.isin(TAGS[-2:]))&(s.method.isin([PRIMARY,BASE,"gap"]))&(s.reference=="external")]
    print(f[["tag","method","rule","matched","controls","effective_controls","win"]].round(4).to_string(index=False))
    d=p[(p.method==PRIMARY)&(p.subset=="other")&p.tag.isin(TAGS[-2:])]
    print(d.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
