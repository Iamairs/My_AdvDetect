"""Compare four ways of holding the convolution factors fixed with simpler single-pass baselines."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import I, M, R, P, TAGS, inputs, require, table, keep, thresholds, auc
from late053 import L, TYPES, load
from pilot053 import screen

METHODS=[t+"_"+k for k in ("share","low","total") for t in TYPES]
FOCUS=[L["primary"],*L["auxiliary"],*L["comparisons"]]


def extend(items,split):
    for t,a in items.items():
        obs=load("calibration") if t=="calibration" else load(split,t)
        np.testing.assert_array_equal(a["pred"],obs["z"].argmax(1))
        for k in METHODS:
            a[k]=obs[k].astype(float)
    return items


def checks(items,keys):
    cal=items["calibration"]
    for tag,a in items.items():
        s=keep(tag,a)
        for key in keys:
            t=thresholds(cal,key)[0]
            values=a[key][s]
            yield dict(tag=tag,method=key,threshold=t,n=len(values),rate=(values>t).mean(),
                       auc=auc(values,items["normal"][key]) if tag in TAGS else np.nan,
                       median=np.median(values),q05=np.quantile(values,.05),q95=np.quantile(values,.95))


def main(split):
    a=extend(inputs(split),split)
    keys=METHODS+L["comparisons"]
    s,p=screen(a,keys,"late/"+split)
    table("late/"+split+"_cells",list(checks(a,keys)))
    print("Registered factor checks passing:",[m for m in FOCUS[:4] if p[m]],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["screen","held"])
    with threadpool_limits(R["cpu_threads"]):
        main(parser.parse_args().split)
