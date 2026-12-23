"""When is a displacement persistent at shifted positions? Offline paired diagnostics only."""

import numpy as np
import pandas as pd
from common import OLD, OUT, MODELS, PLAN, EPS, require, split
from decision import fold_array
from evaluate import inputs, family
from response import zero_mean


def squared(x):
    return np.einsum("ij,ij->i", x, x)


def paired_terms(center, average, ids):
    # Difference in differences: R1 = R0 + (center change - neighbor change).
    step = center - center[ids]
    neighborhood = average - average[ids]
    diff = step - neighborhood
    norm_step = squared(step)
    norm_neigh = squared(neighborhood)
    prior = (center - average)[ids]
    base = squared(prior)
    extra = squared(diff)
    cross = 2 * np.einsum("ij,ij->i", prior, diff)
    actual = squared(center - average)
    require(np.allclose(base + extra + cross, actual, atol=1e-9), "energy decomposition")
    scale = center.shape[1]
    return dict(
        center_rms=np.sqrt(norm_step / scale),
        surround_rms=np.sqrt(norm_neigh / scale),
        cosine=np.einsum("ij,ij->i", step, neighborhood)
        / np.maximum(np.sqrt(norm_step * norm_neigh), EPS),
        persistence=np.einsum("ij,ij->i", step, neighborhood) / np.maximum(norm_step, EPS),
        relative_change=np.sqrt(extra / np.maximum(norm_step, EPS)),
        change_rms=np.sqrt(extra / scale),
        base_energy=base / scale,
        new_energy=actual / scale,
        extra_energy=extra / scale,
        cross_energy=cross / scale,
    )


def per_model(name):
    ev, scores, info, ids, roles, ok, success = inputs(name)
    m = PLAN["models"][name]["n_cal"]
    with np.load(OUT / f"{name}_views.npz") as a:
        mean = a["mean2"][m:].astype(float)
        views = a["views"][m:].astype(float)
        with np.load(OLD / f"{name}_features.npz") as prior:
            center = np.concatenate((prior["x2"], a["x2"])).astype(float)
    z = info["distribution"].astype(float)
    require(
        np.allclose(
            squared(center - mean) / center.shape[1], scores["view_late"], rtol=1e-4, atol=1e-7
        ),
        "feature energy replay",
    )
    deep = paired_terms(center, mean, ids)
    output = paired_terms(zero_mean(z), zero_mean(views.mean(1)), ids)
    pred = z.argmax(1)
    neighbor = views.argmax(2)
    y = ev["label"][ids]
    f = fold_array(len(ok), split(ev["scene"]))[ids]
    t = pd.read_csv(OUT / f"{name}_self_cuts.csv")
    with np.load(OUT / f"{name}_self.npz") as d:
        alarm = d["self_consensus_flag"]
        orig = d["original_flag"]
        cutoff = t["self_consensus"].to_numpy()[f]
        require(np.all(cutoff < 1), "finite priority tier dominates")
        limit = cutoff / (1 - cutoff)
        e = scores["view_late"] / t["q_view_late"].to_numpy()[f] / limit
        a = scores["centered"] / t["q_centered"].to_numpy()[f] / limit
        clash = (pred != views.mean(1).argmax(1)) & (neighbor != pred[:, None]).all(1)
        require(np.array_equal((e > 1) | (a > 1) | clash, alarm), "threshold events")
        basecut = pd.read_csv(
            OUT / f"{name}_thresholds.csv", usecols=["original"]
        ).original.to_numpy()[ids]
        require(np.array_equal(scores["original"] > basecut, orig), "baseline events")
        ratio = scores["original"] / basecut
        data = dict(
            id=ids,
            fold=f,
            true=y,
            pred=pred,
            scene=ev["scene"][ids],
            az=ev["az"][ids],
            ok=ok[ids],
            success=success,
            orig=orig,
            alarm=alarm,
            deep=e,
            output=a,
            conflict=clash,
            margin=-scores["margin"],
            distance=scores["distance"],
            reference_ratio=ratio,
            all_keep=(neighbor == pred[:, None]).all(1),
            n_same=(neighbor == pred[:, None]).sum(1),
            adjacent_true=(neighbor == y[:, None]).mean(1),
            vote_true=views.mean(1).argmax(1) == y,
            center_won=(neighbor == pred[:, None]).mean(1),
            **{"h_" + k: v for k, v in deep.items()},
            **{"z_" + k: v for k, v in output.items()},
        )
    frame = pd.DataFrame(data)
    frame["condition"] = np.repeat(list(roles), [j.stop - j.start for j in roles.values()])
    frame["model"] = name
    # Save an auditable index and the scalar quantities. No images are exported.
    frame.to_csv(
        OUT / f"{name}_paired.csv.gz", index=False, compression="gzip", float_format="%.8g"
    )
    stats = []
    for role in roles:
        p = frame.loc[frame.condition == role]
        if role == "normal":
            subsets = {"all": p, "wrong": p[~p.ok], "correct": p[p.ok]}
        else:
            q = p[p.success]
            subsets = {
                "all": q,
                "hit": q[q.alarm],
                "miss": q[~q.alarm],
                "lost": q[q.orig & ~q.alarm],
                "gained": q[~q.orig & q.alarm],
            }
        for group, g in subsets.items():
            if g.empty:
                continue
            x, y, c = g.deep > 1, g.output > 1, g.conflict
            row = dict(
                model=name,
                condition=role,
                family="normal" if role == "normal" else family(role),
                subset=group,
                n=len(g),
                old=g.orig.sum(),
                new=g.alarm.sum(),
                deep_only=(x & ~y & ~c).sum(),
                out_only=(~x & y & ~c).sum(),
                vote_only=(~x & ~y & c).sum(),
                any_deep=x.sum(),
                any_out=y.sum(),
                any_vote=c.sum(),
                all_keep=g.all_keep.sum(),
                neighbors_correct=g.adjacent_true.mean(),
                mean_win=g.vote_true.mean(),
                central_stays=g.center_won.mean(),
            )
            for col in [
                "margin",
                "distance",
                "reference_ratio",
                "deep",
                "output",
                *[v for v in g if v.startswith(("h_", "z_"))],
            ]:
                row["med_" + col] = g[col].median()
            stats.append(row)
    return stats


if __name__ == "__main__":
    stats = [r for name in MODELS for r in per_model(name)]
    p = pd.DataFrame(stats)
    p.to_csv(OUT / "paired_summary.csv", index=False)
    cols = [
        "condition",
        "subset",
        "n",
        "new",
        "all_keep",
        "med_h_center_rms",
        "med_h_cosine",
        "med_h_relative_change",
        "med_z_cosine",
        "med_deep",
        "med_output",
        "med_reference_ratio",
    ]
    print(
        p[(p.model == "vgg19") & p.condition.isin(["fgsm_8_255", "pgd_8_255", "fgsm_4_255"])][cols]
        .round(3)
        .to_string(index=False)
    )
