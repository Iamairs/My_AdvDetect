"""Post hoc: transfer the diagnostic score cutoffs from screen to held scenes unchanged."""
import numpy as np
import pandas as pd
from common051 import OUT, E, TAGS, require, save_table
from held051 import H
from held_report051 import read, METHODS
from scores051 import read_scores
from ablate051 import K
from evaluate051 import cut


def report():
    recorded = pd.read_csv(OUT/"descriptive_fpr.csv", encoding="utf-8", float_precision="round_trip")
    screen = recorded[(recorded.panel=="screen") & (recorded["mode"]=="all")].set_index("method")
    normal_roles = ["normal",*H["controls"]]
    source = {t:read_scores(t,K) for t in normal_roles}
    test = {t:read(t) for t in normal_roles+list(TAGS)}
    a = set(np.concatenate([s["scene"] for s in source.values()]))
    b = set(np.concatenate([s["scene"] for s in test.values()]))
    require(a.isdisjoint(b), "screen/held overlap")
    rows = []
    for m in METHODS:
        t = max(cut(s[m], E["fpr"][0], False) for s in source.values())
        require(t==screen.loc[m,"diagnostic_cut"], (m,t,"exact original cutoff"))
        tprs = {}
        for tag in TAGS:
            v = test[tag]
            tprs[tag] = float((v[m][v["success"]]>t).mean())
        out = dict(method=m, cutoff=t, binding=screen.loc[m,"limiting_group"],
                   mean_tpr=np.mean(list(tprs.values())),**tprs)
        for group in normal_roles:
            v = test[group][m]
            out[group+"_n"], out[group+"_alarms"] = len(v), int((v>t).sum())
            out["fpr_"+group] = (v>t).mean()
        out["all_below_cap"] = all(out["fpr_"+k]<=E["fpr"][0] for k in normal_roles)
        rows.append(out)
    f = save_table("held/transfer", rows)
    print(f.round(5).to_string(index=False))


if __name__=="__main__":
    report()
