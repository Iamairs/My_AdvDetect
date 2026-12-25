"""Fit on 17° normal inputs only. Test the derivative hypothesis on disjoint scenes."""
import time
import numpy as np
import torch

from experiment import (OUT, P, DEV, data, require, classifier, tensor, sections, to_numpy,
                        arrays, identity, to_csv, cluster_weights, cluster_means, interval)
from methods import (L, S, LINEAR, forward, unit, margin_direction, directional, phase,
                     fit_linear, fit_period, output_stats)


def source_scenes(name):
    return np.array([r["parent_scene"] for r in data.records()[name]])


def source(net, name, pace, fitted=None):
    clean = data.clean(name)
    y = data.labels(name)
    blocks = []
    for s in sections(len(clean), pace):
        x, labels = tensor(clean[s]).requires_grad_(True), tensor(y[s])
        h, z = forward(net, x)
        v, norm, alt = margin_direction(x, z, labels)
        obs = dict(h=h, z=z, norm=norm)
        if fitted is not None:
            # Independent scalar VJP for the actual learned function, used for controls.
            w = tensor((fitted["weights"][:, 0] / fitted["sd"]).astype(np.float32))
            g, = torch.autograd.grad((h @ w).sum(), x, retain_graph=True)
            obs.update(v=v, g=g)
        slope = directional(x, h, dict(slope=v))["slope"]
        with torch.no_grad():
            W = net.backbone.fc.weight
            by_head = ((W[alt] - W[labels])*slope).sum(1)
            err = (by_head-norm).abs()/norm.clamp_min(L["floor"])
            require(err.max().item() <= L["check_rtol"], "chain rule")
            obs.update(slope=slope, relative_error=err)
            if fitted is None:
                step = L["finite_rms_255"] * np.sqrt(x[0].numel())/255
                h2, _ = forward(net, (x + v * step).clamp(0, 1))
                obs["finite_gap"] = (h2-h) / step
            for key, p in (("p2", S["primary"]), ("p4", S["secondary"])):
                obs[key] = phase(x, p)
                obs["grad_"+key] = phase(v, p)
                obs["sign_"+key] = phase(unit(v.sign())[0], p)
            blocks.append(to_numpy(obs))
    a = arrays(blocks)
    print(name, len(a["h"]), "zero gradients", (a["norm"] <= L["floor"]).sum(),
          "chain error", a["relative_error"].max(), flush=True)
    return a


def independent_directions(v, scene):
    rng = np.random.default_rng(P["seed"])
    require(2*np.unique(scene, return_counts=True)[1].max() <= len(v), "unbalanced groups")
    for _ in range(100000):
        idx = rng.permutation(len(v))
        if (scene[idx] != scene).all():
            break
    else:
        raise ValueError("scene permutation")
    noise = rng.standard_normal(v.shape, dtype=np.float32)
    noise /= np.maximum(np.linalg.norm(noise, axis=1, keepdims=True), L["floor"])
    return v[idx], noise * np.linalg.norm(v, axis=1, keepdims=True)


def inspect_dev(a, params):
    scene, labels = source_scenes("dev"), data.labels("dev")
    v, g = [a[k].reshape(len(scene), -1) for k in ("v", "g")]
    shuffled, random = independent_directions(v, scene)
    values = dict(zip(LINEAR, ((a["slope"] / params["sd"]) @ params["weights"]).T))
    true_grad = np.einsum("ij,ij->i", v, g)
    err = abs(true_grad - values["derivative"])
    require(np.allclose(true_grad, values["derivative"], rtol=1e-4, atol=1e-4), "JVP vs VJP")
    values["shuffled"] = np.einsum("ij,ij->i", shuffled, g)
    values["random"] = np.einsum("ij,ij->i", random, g)
    values["minus_shuffled"] = values["derivative"] - values["shuffled"]
    values["minus_random"] = values["derivative"] - values["random"]
    weights, group = cluster_weights(scene)
    stats = []
    for k, x in values.items():
        lo, hi = interval(cluster_means(x, group, weights))
        stats.append(dict(key=k, mean=x.mean(), median=np.median(x), positive=(x>0).mean(), low=lo, high=hi))
    tbl = to_csv("dev", stats).set_index("key")
    print(tbl.round(5).to_string())
    cs = np.bincount(labels, values["derivative"])
    frac = cs.clip(min=0) / max(cs.clip(min=0).sum(), L["floor"])
    to_csv("dev_by_class", [dict(label=name, n=(labels == k).sum(), share=frac[k],
                                 **{key:x[labels == k].mean() for key, x in values.items()})
                            for k, name in enumerate(data.manifest()["class_names"])])
    passed = (tbl.loc[["derivative","minus_random","minus_shuffled"], "low"].min() > 0
              and frac.max() < L["max_class_share"])
    data.store_pack(OUT/"development.npz", dict(scene=scene, label=labels, **values),
                    dict(source=identity("fit.py")))
    return dict(passed=bool(passed), max_class_share=float(frac.max()),
                positive_classes=int((cs>0).sum()), error=float(err.max()))


def describe(a, params):
    p, margin = output_stats(a["z"])
    x = (a["h"]-params["mu"])/params["sd"]
    score = x @ params["weights"]
    corr = np.corrcoef(np.column_stack((score, a["z"], p, margin)), rowvar=False)
    stat = dict(n=len(x), zero=int((a["norm"]<=L["floor"]).sum()),
                max_chain_error=float(a["relative_error"].max()),
                correct=int((a["z"].argmax(1)==data.labels("fit" if "finite_gap" in a else "dev")).sum()),
                response=((a["slope"]/params["sd"]) @ params["weights"]).mean(0).tolist(),
                max_logits_corr=float(np.max(abs(corr[0, len(LINEAR):-2]))),
                p_corr=float(corr[0, -2]), gap_corr=float(corr[0, -1]))
    for k in ("p2","p4"):
        for inp in ("grad_", "sign_"):
            t = params["template_"+k]
            v = a[inp+k].astype(float)
            m = v.mean(0)
            stat[inp+k] = dict(cosine=float(np.sum(t*m)/np.linalg.norm(m)),
                               positive=float(((v*t).sum((1,2))>0).mean()))
    return stat


def fit():
    start, pace = time.perf_counter(), data.Pace()
    net = classifier()
    require(not set(source_scenes("fit")) & set(source_scenes("dev")), "fit dev overlap")
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        a = source(net, "fit", pace)
        params = {**fit_linear(a, data.labels("fit")), **fit_period(a)}
        dev = source(net, "dev", pace, params)
    OUT.mkdir(parents=True, exist_ok=True)
    gate = inspect_dev(dev, params)
    info = dict(fit=describe(a, params), dev=describe(dev, params), gate=gate,
                rank=int(params["rank"]), source=identity("fit.py"), weight=P["weight_sha256"],
                seconds=time.perf_counter()-start, max_gpu_C=pace.maximum)
    data.store_pack(OUT/"params.npz", params, info)
    print(info, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    fit()
