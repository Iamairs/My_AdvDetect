"""Class identity and small margins: compare the same calibration false-alarm count."""
import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from common053 import P,R,HERE,TAGS,require,table,keep,mean,read
from rivals053 import joined
from diagnose053 import comparison, win

D=yaml.safe_load((HERE/"disagreement.yaml").read_text("utf-8"))


def match_count(x,count):
    require(0<count<len(x),"nontrivial alert count")
    t=np.sort(x)[-(count+1)]
    require((x>t).sum()==count,"tie at budget")
    return t


def cases(items):
    cal=items["calibration"]
    rule=D["rule"]
    t=D["neutral_ratio"]
    n=int((cal[rule]>t).sum())
    thresholds={k:match_count(cal[k],n) for k in D["comparisons"]}
    thresholds[rule]=t
    for tag,a in items.items():
        use=keep(tag,a)
        changed=a["cost"].argmin(1)!=a["pred"]
        np.testing.assert_array_equal(changed,a[rule]>t)
        pos=changed&use
        wrong=(a["pred"]!=a["label"])&use
        for k,v in thresholds.items():
            flag=(a[k]>v)&use
            yield dict(tag=tag,method=k,threshold=v,n=use.sum(),alarms=flag.sum(),rate=mean(flag[use]),
                       cal_n=len(cal["ids"]),budget=n,both=(flag&pos).sum(),
                       only_rule=(pos&~flag).sum(),only_other=(flag&~pos).sum(),
                       wrong=wrong.sum(),wrong_alarm=(flag&wrong).sum(),right_alarm=(flag&~wrong).sum())


def paired(items):
    for tag in D["focus"]:
        a=items[tag]
        ok=keep(tag,a)
        x={k:a[k][ok] for k in set(D["margin_methods"]+["scene","pred"])}
        for control in D["margin_controls"]:
            y=items[control]
            _,_,choices=comparison(x,y)
            for rule,valid in choices.items():
                i,j=np.where(valid)
                sizes=np.bincount(i,minlength=ok.sum())
                used=sizes>0
                for k in D["margin_methods"]:
                    result=win(x[k][i],y[k][j])
                    avg=np.bincount(i,weights=result,minlength=ok.sum())[used]/sizes[used]
                    yield dict(tag=tag,method=k,reference=control,rule=rule,n=ok.sum(),
                               matched=used.sum(),controls=len(set(j)),pairs=len(i),win=mean(avg))


def stability(items,results):
    """Check original flags on images selected by independent q8 predictions. No q8 score is fitted."""
    limits=results[results.tag=="calibration"].set_index("method")["threshold"].to_dict()
    for tag in D["focus"]:
        a=items[tag]
        b=read(D["source"],"q8_"+tag)
        n=items["normal"]
        for k in ("label","scene","success","ids"):
            np.testing.assert_array_equal(a[k],b[k])
        ok=a["success"]&(a["pred"]!=a["label"])&(n["pred"]==n["label"])
        same=b["pred"]!=b["label"]
        for group,use in (("common",ok&same),("restored",ok&~same)):
            rule=a[D["rule"]]>limits[D["rule"]]
            for k,v in limits.items():
                flag=a[k]>v
                yield dict(tag=tag,group=group,method=k,n=use.sum(),hits=(flag&use).sum(),
                           both=(rule&flag&use).sum(),only_rule=(rule&~flag&use).sum(),
                           only_other=(flag&~rule&use).sum(),rate=mean(flag[use]))


def main():
    items=joined(D["source"])
    d=table("rivals/same_budget",list(cases(items)))
    q=table("rivals/stability",list(stability(items,d)))
    print(q[q.method.isin([D["rule"],"gap"])].to_string(index=False))
    m=table("rivals/matched",list(paired(items)))
    results=d.pivot(index="method",columns="tag",values="rate")
    results["six"]=results[TAGS[:6]].mean(1)
    results["average"]=results[TAGS].mean(1)
    print(results[["average","six",*TAGS[-2:],"calibration",*P["ordinary"]]].mul(100).round(2).to_string())
    print(m[m.rule=="tight"].pivot(index=["tag","matched","controls","reference"],
                                    columns="method",values="win").round(3).to_string())


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        main()
