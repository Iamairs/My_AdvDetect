"""Post hoc comparisons. Matched clean chips and labels never enter a detector."""
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from common052 import R, TAGS, table, require
from evaluate052 import FOLDS, H, inputs, thresholds

PRIMARY = H["secondary"]
PARTS = ("kernel_all_flat","kernel_all_total",PRIMARY)


def compare(a,ref):
    """Geometric means give an exact multiplicative decomposition."""
    values = []
    result = {}
    for k,name in zip(PARTS,("numerator","denominator","fraction"),strict=True):
        require(np.min(a[k])>0 and np.min(ref[k])>0,"log scale")
        v = np.log(a[k]).mean()-np.log(ref[k]).mean()
        values.append(v)
        result[name] = np.exp(v)
    np.testing.assert_allclose(values[0]-values[1],values[2],atol=1e-10)
    return result


def subset(a,i):
    return {k:a[k][i] for k in PARTS}


def decomposition(items):
    n = items["normal"]
    for tag,a in items.items():
        if tag in ("normal","calibration"):
            continue
        if tag=="external":
            # No paired reference on new vehicles. Keep the comparison within a true class.
            for label in np.unique(a["label"]):
                v = a["label"]==label
                u = n["label"]==label
                yield dict(tag=tag,comparison="same_label",label=label,n=v.sum(),ref_n=u.sum(),
                           **compare(subset(a,v),subset(n,u)))
            continue
        np.testing.assert_array_equal(n["ids"],a["ids"])
        use = a["success"] if tag in TAGS else np.ones(len(n["ids"]),bool)
        p,q = subset(a,use),subset(n,use)
        yield dict(tag=tag,comparison="paired",label="all",n=use.sum(),ref_n=use.sum(),**compare(p,q),
                   fraction_up=(p[PRIMARY]>q[PRIMARY]).mean(),
                   flat_up=(p[PARTS[0]]>q[PARTS[0]]).mean(),
                   total_down=(p[PARTS[1]]<q[PARTS[1]]).mean())


def overlap(items):
    cal = items["calibration"]
    for tag,a in items.items():
        if tag=="calibration":
            continue
        sel = a["success"] if tag in TAGS else slice(None)
        v = a[PRIMARY][sel]
        first = v > thresholds(cal,PRIMARY)[0]
        for key in ("kernel_flat","head_flat","kernel_all_flat","kernel_all_random_share",
                    "b_raw_pred","a_pos_pred","ordered","vote","gap","raw_max","black","surprise"):
            u = a[key][sel]
            second = u > thresholds(cal,key)[0]
            corr = float(spearmanr(v,u).statistic) if len(np.unique(u))>1 else np.nan
            yield dict(tag=tag,reference=key,n=len(v),rho=corr,
                       both=(first&second).sum(),only_share=(first&~second).sum(),
                       only_reference=(~first&second).sum(),neither=(~first&~second).sum())


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        for split in FOLDS:
            items=inputs(split)
            table(split+"/overlap",list(overlap(items)))
            result = table(split+"/decomposition",list(decomposition(items)))
            print(split,result.round(4).to_string(index=False),sep="\n")
