"""Post-hoc, paired diagnostics on existing chips. No paired quantity is a detection score."""
import numpy as np
import torch

from experiment import (MODEL, OUT, P, TAGS, data, require, classifier, tensor, sections,
                        to_numpy, arrays, identity, to_csv, cluster_weights, cluster_means, interval)
from methods import forward, margin_direction, S
from capture047 import scores


def gradients(net, normal, ref, params, pace):
    w = tensor((params["weights"][:, 0] / params["sd"]).astype("float32"))
    chunks = []
    for sl in sections(len(normal), pace):
        x = tensor(normal[sl]).requires_grad_(True)
        h,z = forward(net, x)
        v, length, _ = margin_direction(x, z, tensor(ref["label"][sl]))
        g, = torch.autograd.grad((h @ w).sum(), x)
        chunks.append(to_numpy(dict(g=g.flatten(1), v=v.flatten(1), norm=length,
                                    pred=z.argmax(1), h=h)))
    a = arrays(chunks)
    require(np.array_equal(a["pred"], ref["pred"]), "normal predictions")
    raw = ((a["h"]-params["mu"])/params["sd"]) @ params["weights"][:,0]
    require(np.allclose(raw, ref["derivative"]), "same initial point")
    return a["v"], a["g"], a["norm"]


def dot(x,y):
    return np.einsum("ij,ij->i", x, y, dtype=np.float64)


def explain():
    normal, ref = data.clean("normal"), scores("normal")
    params = data.read_pack(OUT/"params.npz", dict(source=identity("fit.py")))
    v, g, norm = gradients(classifier(), normal, ref, params, data.Pace())
    local = dot(v,g)
    w, grp = cluster_weights(ref["scene"])
    lo, hi = interval(cluster_means(local, grp, w))
    local_info = dict(n=len(local), zero=int((norm==0).sum()), mean=local.mean(), positive=(local>0).mean(),
                      low=lo, high=hi, normal_sd=ref["derivative"].std(ddof=1))
    print(local_info, flush=True)
    rows, pattern = [], []
    details = dict(local=local)
    for tag in TAGS:
        a = scores(tag)
        take = a["success"]
        ids = a["ids"][take]
        r = (data.cached(MODEL, tag, normal)[take] - normal[ids]).reshape(len(ids), -1)
        length = np.linalg.norm(r, axis=1)
        pred = dot(g[ids], r)
        observed = a["derivative"][take] - ref["derivative"][ids]
        align = dot(v[ids], r) / length
        details.update({tag+"_ids":ids, tag+"_pred":pred, tag+"_observed":observed, tag+"_cos":align})
        rows.append(dict(tag=tag, n=len(ids), median_l2=np.median(length), local_pos=(local[ids]>0).mean(),
                         median_cos=np.median(align), predicted_positive=(pred>0).mean(),
                         actual_positive=(observed>0).mean(), actual_negative=(observed<0).mean(),
                         up_then_down=int(((pred>0)&(observed<0)).sum()),
                         down_then_up=int(((pred<0)&(observed>0)).sum()),
                         predicted_mean=pred.mean(), actual_mean=observed.mean(),
                         correlation=np.corrcoef(pred, observed)[0,1]))
        def col(k):
            return a[k][take].astype(float)
        rms_ratio = np.maximum(col("rms"), col("control_rms")) / np.maximum(
            np.minimum(col("rms"), col("control_rms")), 1e-12)
        good = (rms_ratio<=S["rms_ratio"]) & (abs(col("hf")-col("control_hf"))<=S["hf_gap"])
        bg = ref["period"][ids]
        effect = col("period")-bg
        sd = ref["period"].std(ddof=1)
        pairs = col("period")-col("control_period")
        pattern.append(dict(tag=tag, n=len(ids), positive_delta=(col("delta_period")>0).mean(),
                            isolated_mean_sd=col("delta_period").mean()/sd, total_mean_sd=effect.mean()/sd,
                            total_median_sd=np.median(effect)/sd, positive_effect=(effect>0).mean(),
                            cross_mean_sd=(effect-col("delta_period")).mean()/sd,
                            matched=int(good.sum()), wins=int((pairs[good]>0).sum()),
                            fraction=(pairs[good]>0).mean(), mean_pair_sd=pairs[good].mean()/sd,
                            isolated_win=(col("delta_period")[good]>col("control_delta")[good]).mean(),
                            energy_win=(col("energy")[good]>col("control_energy")[good]).mean()))
        print(tag, "predicted positive", rows[-1]["predicted_positive"],
              "actual positive", rows[-1]["actual_positive"], flush=True)
    to_csv("direction_check", rows)
    to_csv("period_check", pattern)
    data.store_pack(OUT/"paired_only.npz", details,
                    dict(source=identity("fit.py","capture047.py","diagnose.py"), normal=local_info))


if __name__ == "__main__":
    torch.set_num_threads(2)
    explain()
