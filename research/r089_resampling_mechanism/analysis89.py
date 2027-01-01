"""Paired summaries for the frozen resampling experiment."""
import numpy as np
from observe89 import P, K, PRIMARY, DEST, HERE, OUT, check, start, save, read, digest, write, signature

B = P["bootstrap"]


def pairs(ds, name, roles=None):
    prefix = ds+"/"+name+"/"
    folder = DEST / ds / name
    meta = read(DEST / "observations.json")
    check(meta["signature"] == signature() and meta["frozen"] == P["frozen"], "observation identity")
    data = {}
    for role in roles or (["normal", "direct", "transfer"] if name == P["transfer"] else ["normal", "direct"]):
        path = folder / (role+".npz")
        check(meta["files"][prefix+role] == digest(path), path)
        with np.load(path, allow_pickle=False) as f:
            idx = (f["views"][:, 0] == f["label"]) == (role == "normal")
            data[role] = {k: v[idx] for k, v in f.items()}
    shared = np.array(sorted(set.intersection(*(set(x["ids"]) for x in data.values()))))
    for role, pack in data.items():
        check((np.diff(pack["ids"]) > 0).all(), "ordered IDs")
        take = np.searchsorted(pack["ids"], shared)
        data[role] = {k: v[take] for k, v in pack.items()}
        for k in ("scene", "label", "ids"):
            np.testing.assert_array_equal(data[role][k], data["normal"][k])
    return data


def resample(ds, normal):
    rng = np.random.default_rng(B["seed"])
    n = len(normal["ids"])
    for first in range(0, B["repeats"], B["chunk"]):
        m = min(B["chunk"], B["repeats"]-first)
        if ds == "mstar":
            scenes, labels = np.unique(normal["scene"], return_inverse=True)
            q = len(scenes)
            w = rng.multinomial(q, np.full(q, 1/q), size=m)[:, labels]
        else:
            w = np.empty((m, n), np.int32)
            for label in np.unique(normal["label"]):
                mask = normal["label"] == label
                q = int(mask.sum())
                w[:, mask] = rng.multinomial(q, np.full(q, 1/q), size=m)
        yield w


def quantile50(x, w):
    order = np.argsort(x)
    border = w[:, order].cumsum(1, dtype=np.int32)
    half = border[:, -1:]/2
    a, b = (border < half).sum(1), (border <= half).sum(1)
    return (x[order[a]].astype(float)+x[order[b]].astype(float))/2


def intervals(ds, name, packs):
    reference = packs["normal"]
    metrics = ["half_cos", "held", "copy_var", "h_coherent", "pixels_total"]
    records = {}
    for w in resample(ds, reference):
        for field in metrics:
            base = quantile50(reference[field], w)
            for role, p in packs.items():
                val = quantile50(p[field], w)
                op = "diff" if field == "half_cos" else "ratio"
                delta = val-base if op == "diff" else val/base
                for key, vec in [("median", val), (op, delta)]:
                    if role != "normal" or key == "median":
                        records.setdefault((field, role, key), []).append(vec)
    rows = []
    for (field, role, op), chunks in records.items():
        data = np.concatenate(chunks)
        lo, hi = np.quantile(data, [.025, .975])
        x = np.median(packs[role][field])
        y = np.median(reference[field])
        z = {"median": x, "diff": x-y, "ratio": x/y}[op]
        rows.append(dict(dataset=ds, target=name, group=role, field=field, statistic=op,
                         estimate=z, low=lo, high=hi))
    return rows


def summary(ds, name, packs):
    rows, layers = [], []
    neg = packs["normal"]
    for role, s in packs.items():
        n = len(s["ids"])
        info = dict(dataset=ds, target=name, group=role, n=n)
        held = s["held"]
        pair_n = s["half_a"] + s["half_b"]
        v = s["copy_var"]
        stable = np.all(s["views"] == s["views"][:, :1], 1)
        np.testing.assert_allclose(s["main"][stable], held[stable], rtol=1.e-5)
        np.testing.assert_allclose(s["md_total"], held+v*(K-1)/K, rtol=3.e-5, atol=1.e-8)
        check(np.abs(s["half_cos"]).max() < 1.0001, "cosine")
        q = np.quantile(s["half_cos"], [.05, .50, .95])
        rows.append(dict(**info, stable=stable.sum(), rms_255=np.median(s["pixels_total"]**.5)*255,
                   score=np.median(s["main"]), held=np.median(held), variance=np.median(v),
                   q=np.median(held/(v*(1.+1./K))), hshare=np.median(held/s["md_total"]),
                   half_cos=q[1], cosine_p05=q[0], cosine_p95=q[2], raw_cos=np.median(s["half_cos_raw"]),
                   independent=np.median(pair_n), linear_gain=np.median(1+s["cross"]/pair_n),
                   relative_interaction_sq=np.median(s["interaction"]/held),
                   gap=np.median(s["gap"]), gap_drop=np.median(s["gap_drop"]),
                   gap_drop_all=np.mean(s["smaller"] == K), gap_drop_mean=np.mean(s["gap_drop"] > 0),
                   delta_beats_paired=np.mean(held > neg["held"]), direction_beats_paired=np.mean(
                       s["half_cos"] > neg["half_cos"]) if role != "normal" else None))
        if role == "normal":
            continue
        for k in ["pixels"] + (P["stages"] if name == PRIMARY else []) + ["h", "md"]:
            field = k+"_coherent" if k != "md" else "held"
            all_steps = k+"_total"
            c, a = neg[field], s[field]
            layers.append(dict(**info, feature=k, clean=np.median(c), perturbed=np.median(a),
                               ratio=np.median(a)/np.median(c), pairwise_median=np.median(a/c),
                               avg_energy_ratio=np.median(s[all_steps])/np.median(neg[all_steps]),
                               fraction_clean=np.median(c/neg[all_steps]),
                               fraction_positive=np.median(a/s[all_steps])))
    return rows, layers


def main():
    start()
    rows, layers, ci = [], [], []
    for ds in P["conditions"]:
        for name in [PRIMARY] + ([P["comparator"], P["transfer"]] if ds == "mstar" else []):
            packs = pairs(ds, name)
            r, t = summary(ds, name, packs)
            rows.extend(r)
            layers.extend(t)
            ci.extend(intervals(ds, name, packs))
            print(ds, name, len(packs["normal"]["ids"]), [round(float(q["half_cos"]), 4) for q in r], flush=True)
    for file, results in (("pairs.csv", rows), ("stages.csv", layers), ("intervals.csv", ci)):
        save(file, results)
    write(DEST / "report.json", dict(source=digest(DEST / "observations.json"),
          code=signature("analysis89.py"), files={k: digest(DEST/k) for k in
          ("pairs.csv", "stages.csv", "intervals.csv")}))


if __name__ == "__main__":
    main()
