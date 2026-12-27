"""Retrospective. Match the observed false-alarm count of the discrete change rule exactly."""
import numpy as np

from base057 import S, TAGS, check, write, digest
from report057 import REPORT, read_groups, selected, save
from change057 import changes
from intervals057 import weight_plan, describe, rates, quantile, ALPHA
from readout056 import threshold


def cut_at_count(scores, w, count):
    order = np.argsort(scores)
    cum = np.cumsum(w[:,order], 1)
    desired = cum[:,-1] - count
    check(np.all(desired > 0), "empty normal group")
    cut = scores[order[(cum < desired[:,None]).sum(1)]]
    higher = np.sum(w * (scores[None,:] > cut[:,None]), axis=1)
    ties = np.sum(w * (scores[None,:] == cut[:,None]), axis=1)
    check((ties>0).all(), "an observed cutoff must have positive multiplicity")
    fraction = (count-higher)/ties
    check(((fraction>=0) & (fraction<1)).all(), "boundary weight")
    return cut, fraction


def main():
    data = changes(read_groups())
    n = data["normal"]
    c, wc, p, w = weight_plan(data)
    key = "changes_replace"
    q = quantile(n[key][c], wc, ALPHA, True)
    a = n[key][p["normal"]]
    target = np.sum((a[None,:] > q[:,None])*w["normal"], axis=1)
    cut, fraction = cut_at_count(n["margin"][p["normal"]], w["normal"], target)
    check((n["margin"][p["normal"]]>cut[0]).sum()==target[0], "unmatched observed level")
    diff, rows = {}, []
    for tag, d in data.items():
        j = p[tag]
        x = d[key][j]
        y = d["margin"][j]
        change = rates(x,w[tag],q)[0]
        # At tied thresholds in a bootstrap replicate interpolate along the empirical ROC.
        # The real (unresampled) comparison needs no fractional tie credit.
        margin = rates(y,w[tag],cut)[0]
        margin += fraction*np.sum((y[None,:] == cut[:,None])*w[tag],axis=1)/w[tag].sum(1)
        diff[tag] = change-margin
        rows.append(dict(tag=tag, n=len(x), changes=(x>q[0]).sum(), margin=(y>cut[0]).sum(),
                         both=((x>q[0])&(y>cut[0])).sum(),
                         change_only=((x>q[0])&(y<=cut[0])).sum(),
                         margin_only=((x<=q[0])&(y>cut[0])).sum()))
    for family,tags in [("eight",TAGS),("six",TAGS[:6])]:
        diff[family] = np.mean([diff[t] for t in tags], 0)
    save("matched_counts", rows)
    df = save("matched_intervals",[describe(key,"margin",k,v) for k,v in diff.items()])
    print(df[df.metric.isin(["eight","normal","external","cw","deepfool"])].round(5).to_string(index=False))
    check(np.max(np.abs(diff["normal"]))<1e-12 and fraction[0]==0, "FPR budget")
    write(REPORT/"matched.json",dict(script=digest(__file__), parent=digest(REPORT/"change_audit.json"),
          observed_fp=int(target[0]), change_cut=float(q[0]), margin_cut=float(cut[0]),
          interpolated_replicates=int((fraction[1:]>0).sum()),
          reports={p.name:digest(p) for p in REPORT.glob("matched_*.csv")}))


if __name__ == "__main__":
    main()
