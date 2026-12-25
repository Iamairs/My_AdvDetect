"""Descriptive held-set ROC comparison. These cutoffs are never used for primary decisions."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common051 import OUT, E, TAGS, require, save_table
from evaluate051 import cut
from held051 import H
from held_report051 import read, METHODS
from scores051 import read_scores
from ablate051 import K


def constrained(negatives, positives, alpha):
    """For an increasing threshold rule (>), the largest required negative cutoff binds."""
    bounds = {t:cut(v, alpha, calibrate=False) for t, v in negatives.items()}
    limit = max(bounds.values())
    fpr = {t:np.mean(v>limit) for t,v in negatives.items()}
    require(all(v<=alpha for v in fpr.values()), "infeasible scan")
    rates = {t:np.mean(v>limit) for t,v in positives.items()}
    for tag,v in positives.items():
        # At a fixed FPR ceiling, threshold tests are nested. The worst group sets
        # the maximum attainable TPR for the joint condition.
        individual = []
        for neg in negatives.values():
            f, t, _ = roc_curve(np.r_[np.ones(len(v)),np.zeros(len(neg))],
                                np.r_[v,neg],drop_intermediate=False)
            individual.append(t[f<=alpha].max())
        np.testing.assert_allclose(rates[tag], min(individual), atol=1e-12,rtol=1e-12)
    return limit, fpr, rates, max(bounds,key=bounds.get)


def rows(items, panel):
    alpha = E["fpr"][0]
    for m in METHODS:
        pos = {t:items[t][m][items[t]["success"]] for t in TAGS}
        for mode, groups in (("normal",["normal"]), ("all",["normal",*H["controls"]])):
            neg = {t:items[t][m] for t in groups}
            cutoff,fpr,tpr,binding = constrained(neg,pos,alpha)
            row = dict(panel=panel,mode=mode,method=m,alpha=alpha,limiting_group=binding,
                       diagnostic_cut=cutoff,mean_tpr=np.mean(list(tpr.values())), **tpr)
            for t in ["normal",*H["controls"]]:
                row["fpr_"+t] = np.mean(items[t][m]>cutoff)
            yield row


def report(held):
    panels = ["screen","held"] if held else ["screen"]
    out = []
    for panel in panels:
        get = read if panel=="held" else lambda t:read_scores(t,K)
        a = {t:get(t) for t in ["normal",*H["controls"],*TAGS]}
        out.extend(rows(a, panel))
    name = "held/descriptive_fpr" if held else "descriptive_fpr"
    f = save_table(name, out)
    for panel in panels:
        d = "held/results" if panel=="held" else "screen_1024"
        s = pd.read_csv(OUT/(d+"_summary.csv"),encoding="utf-8").set_index("method")
        original=f[(f.panel==panel)&(f["mode"]=="normal")].set_index("method")
        np.testing.assert_allclose(original.loc[METHODS,"mean_tpr"],s.loc[METHODS,"scan5"])
    print(f[f["mode"]=="all"].round(4).to_string(index=False))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--held",action="store_true")
    report(p.parse_args().held)
