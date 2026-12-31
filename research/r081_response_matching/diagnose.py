"""评分后只作解释。比较同一批图对在受扰前后的配对能力，不改变单图分数。"""
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from features import P, OUT, load, data, b, check, Pace, TARGET
from fit import gpu, reload_heads
from evaluate import scores, families


def success(g,i,j):
    gap = g[i,i]+g[j,j]-g[i,j]-g[j,i]
    return float(((gap>0)+.5*(gap==0)).mean()) if len(gap) else np.nan


@torch.inference_mode()
def run():
    b.setup()
    pace = Pace(data())
    pace.queue = OUT/"temperature.json"
    model,_ = reload_heads()
    panel = scores()
    normal = load("normal")
    loc = {k:i for i,k in enumerate(normal["ids"])}
    rows = []
    for family,tags in families(TARGET).items():
        for tag in tags:
            g = load(tag)
            ix = np.array([loc[k] for k in g["ids"]])
            for key in ["ids","label","scene","fold"]:
                np.testing.assert_array_equal(g[key],normal[key][ix])
            check((normal["pred"][ix]==g["label"]).all(),tag)
            i,j = np.triu_indices(len(ix),1)
            mask = (g["label"][i]==g["label"][j]) & (g["scene"][i]!=g["scene"][j])
            i,j = i[mask],j[mask]
            common = g["pred"][i]==g["pred"][j]
            for (name,seed),heads in model.items():
                if name not in ("match","static","fixed"):
                    continue
                pace()
                a,z = P["methods"][name]
                u,v = heads[0](gpu(g[a])),heads[1](gpu(g[z]))
                u0,v0 = heads[0](gpu(normal[a][ix])),heads[1](gpu(normal[z][ix]))
                m0,m = (u0@v0.T).cpu().numpy(),(u@v.T).cpu().numpy()
                key = f"{name}_{seed}"
                np.testing.assert_allclose(1-m.diagonal(),panel[tag][key],atol=2e-6)
                diff = panel[tag][key]-panel["normal"][key][ix]
                rows.append(dict(tag=tag,source=family,method=name,seed=seed,n=len(ix),
                    pairs=len(i),pair_clean=success(m0,i,j),pair_attack=success(m,i,j),
                    same_error_pairs=common.sum(),same_error_clean=success(m0,i[common],j[common]),
                    same_error_attack=success(m,i[common],j[common]),score_increase=(diff>0).mean(),
                    median_change=np.median(diff),mean_change=diff.mean(),
                    middle_cos=(u*u0).sum(1).mean().item(),other_cos=(v*v0).sum(1).mean().item()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"diagnosis.csv",index=False,encoding="utf-8")
    print(df.groupby(["method","source"]).mean(numeric_only=True).round(4).to_string())
    print(df[df.tag=="pgd_4_255"].groupby("method").mean(numeric_only=True).round(4).to_string())


if __name__=="__main__":
    with threadpool_limits(1):
        run()
