"""Diagnostic-only comparisons. Truth and the paired clean image only enter this module."""

import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import D, EPS, P, OUT, MODELS, circular, require
from evidence import grid, by_key, norm, Library
from evaluate import inputs, family, auc, pct
from signals import inputs as signals_input


def delta_parts(lib, x, index, base, cls, angle):
    # One direction for each pair. Reference identity chosen on the anchor, then fixed.
    keys = cls * lib.bins + grid(angle)
    total = np.zeros((len(base), 3))
    discount = np.zeros_like(total)
    hard = np.zeros_like(total)
    null = np.zeros_like(total)
    for key, (i,) in by_key(keys):
        local = lib.models[key]
        for l, (mu, Z, v, rho) in enumerate(local.mats):
            q = (x[l][index[i]] - x[l][base[i]]) / np.sqrt(x[l].shape[1])
            a = (q @ v.T) ** 2
            total[i, l] = norm(q)
            discount[i, l] = a @ rho
            hard[i, l] = a[:, : D["hard_rank"]].sum(1)
            null[i, l] = total[i, l] * rho.sum() / v.shape[1]
    return total, discount, hard, null


def natural_pairs(ev, correct):
    ids = np.flatnonzero(correct)
    angles = ev["az"][ids]
    pairs = circular(angles[:, None], angles[None, :])
    pairs[ev["label"][ids, None] != ev["label"][ids][None, :]] = np.inf
    pairs[ev["scene"][ids, None] == ev["scene"][ids][None, :]] = np.inf
    near = pairs.argmin(1)
    valid = pairs.min(1) <= D["clean_neighbor_deg"]
    lookup = np.full(len(correct), -1)
    lookup[ids[valid]] = ids[near[valid]]
    return lookup


def match_distance(adv, clean, classes, az, scene, log_radius):
    """Greedy nearest log-radius matching without replacement. No residual used to choose pairs."""
    a, b = adv, clean
    selected = []
    for c in np.unique(classes[a]):
        ai = a[classes[a] == c]
        ci = b[classes[b] == c]
        if not len(ci):
            continue
        gap = np.abs(log_radius[ai, None] - log_radius[ci][None, :])
        ga = circular(az[ai, None], az[ci][None, :])
        valid = (
            (gap <= np.log(D["max_ratio"]))
            & (ga <= D["match_deg"])
            & (scene[ai, None] != scene[ci][None, :])
        )
        left, right = np.where(valid)
        useda = set()
        usedc = set()
        for n in np.argsort(gap[left, right], kind="stable"):
            i = ai[left[n]]
            j = ci[right[n]]
            if i not in useda and j not in usedc:
                selected.append([i, j])
                useda.add(i)
                usedc.add(j)
    return np.array(selected, dtype=int).reshape(-1, 2).T


def score_lookup(info):
    # Every candidate at the same known angle was scored once in signals.py.
    rank = info["order"]
    scores = np.empty_like(info["byrank"])
    np.put_along_axis(scores, rank, info["byrank"], axis=1)
    return scores


def run(name):
    ev, scores, info, ids, roles, ok, success = inputs(name)
    _, bank, _, _, m, full, z, ord0, az0, v = signals_input(name)
    x = [a[m:] for a in full]
    lib = Library(bank, v["ref"])
    allscores = score_lookup(info)
    pred = info["order"][:, 0]
    rank = info["byrank"][:, :2].argmin(1)
    I = np.arange(len(ids))
    select = info["order"][I, rank]
    require(np.allclose(allscores[I, select], scores["original"]), "selected branch")
    y = ev["label"]
    az = ev["az"][ids]
    scene = ev["scene"][ids]
    near = natural_pairs(ev, ok)
    clean = np.flatnonzero(near >= 0)
    refdelta = delta_parts(lib, x, near[clean], clean, pred[clean], az[clean])
    lookup = np.zeros(len(y), int)
    lookup[clean] = np.arange(len(clean))
    # Endpoint test keeps the distance-minimizing candidate even when projection would switch it.
    rawbranch = info["raw"].argmin(1)
    rawcls = info["order"][I, rawbranch]
    dist = scores["distance"]
    fixed = allscores[I, rawcls]
    # Distance means squared length per dimension. Caliper is on length, not squared length.
    radius = np.log(np.maximum(dist, EPS)) / 2
    dr = []
    at = []
    matches = []
    paired = []
    for role, j in roles.items():
        if role == "normal":
            continue
        eligible = I[j][success[j]]
        a = eligible[near[ids[eligible]] >= 0]
        c = ids[a]
        a_delta = delta_parts(lib, x, a, c, pred[c], az[c])
        c_delta = [p[lookup[c]] for p in refdelta]
        common = dict(model=name, attack=role, group=family(role))
        for l in range(4):

            def part(data):
                u, v, h, t = [r[:, l] if l < 3 else r.sum(1) for r in data]
                return (
                    np.sqrt(u),
                    v / np.maximum(u, EPS),
                    h / np.maximum(u, EPS),
                    t / np.maximum(u, EPS),
                )

            rn, pn, hn, nn = part(c_delta)
            ra, pa, ha, na = part(a_delta)
            same = (np.maximum(rn, ra) <= D["max_ratio"] * np.minimum(rn, ra)) & (rn > EPS)
            dr.append(
                dict(
                    **common,
                    layer=["early", "middle", "late", "joint"][l],
                    n=len(c),
                    pos=len(eligible),
                    natural_fraction=pct(pn),
                    attack_fraction=pct(pa),
                    natural_hard3=pct(hn),
                    attack_hard3=pct(ha),
                    natural_null=pct(nn),
                    attack_null=pct(na),
                    higher_attack=pct(pa > pn),
                    same_norm=same.sum(),
                    same_natural=pct(pn[same]),
                    same_attack=pct(pa[same]),
                    normal_length_median=np.median(rn),
                    adv_length_median=np.median(ra),
                )
            )
            if l == 3:
                paired.append(
                    pd.DataFrame(
                        dict(
                            **common,
                            original_id=c,
                            normal_neighbor=near[c],
                            gap=circular(az[c], az[near[c]]),
                            natural_radius=rn,
                            attack_radius=ra,
                            natural_fraction=pn,
                            attack_fraction=pa,
                            near_norm=same,
                        )
                    )
                )
        # Both the candidate chosen by the deployed detector and the forced top-1 variant.
        a = eligible
        c = ids[a]
        for tag, cls in [("actual", select), ("top1", pred)]:
            aa = allscores[a, cls[a]]
            ac = allscores[a, cls[c]]
            ca = allscores[c, cls[a]]
            cc = allscores[c, cls[c]]
            direct = ((ac - cc) + (aa - ca)) / 2
            swap = ((ca - cc) + (aa - ac)) / 2
            require(np.allclose(direct + swap, aa - cc), "attribution identity")
            at.append(
                dict(
                    **common,
                    branch=tag,
                    n=len(a),
                    change=pct(cls[a] != cls[c]),
                    normal_own=cc.mean(),
                    normal_other=ca.mean(),
                    adv_original=ac.mean(),
                    adv_own=aa.mean(),
                    feature=direct.mean(),
                    reference=swap.mean(),
                    gain=(aa - cc).mean(),
                    positive_feature=pct(direct > 0),
                    positive_reference=pct(swap > 0),
                    fixed_increase=pct(ac > cc),
                    actual_increase=pct(aa > cc),
                    fixed_median=np.median(ac - cc),
                    actual_median=np.median(aa - cc),
                )
            )
        # Restrict both sides of supplemental experiments to the same pool of images.
        for tag, neg in [("all", ids[j]), ("wrong", ids[j][~ok[ids[j]]])]:
            aa, cc = match_distance(a, neg, rawcls, az, scene, radius)
            drop = 1 - fixed / np.maximum(dist, EPS)
            matches.append(
                dict(
                    **common,
                    control=tag,
                    n=len(aa),
                    available=len(neg),
                    adv_n=len(a),
                    clean_discount=pct(drop[cc]),
                    adv_discount=pct(drop[aa]),
                    adv_larger_distance=pct(dist[aa] > dist[cc]),
                    adv_larger_fixed=pct(fixed[aa] > fixed[cc]),
                    adv_larger_final=pct(scores["original"][aa] > scores["original"][cc]),
                    raw_auc=auc(dist[neg], dist[a]),
                    fixed_auc=auc(fixed[neg], fixed[a]),
                    actual_auc=auc(scores["original"][neg], scores["original"][a]),
                    switched_clean=pct(rawbranch[neg] != rank[neg]),
                    switched_adv=pct(rawbranch[a] != rank[a]),
                )
            )
    for tag, records in [("delta", dr), ("source_effect", at), ("distance_match", matches)]:
        pd.DataFrame(records).to_csv(OUT / f"{name}_{tag}.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(OUT / f"{name}_directions.csv", index=False)
    print(name, "matched", len(clean), "of", ok.sum(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for name in sys.argv[1:] or MODELS:
            run(name)
        for tag in ["delta", "source_effect", "distance_match"]:
            q = pd.concat(
                [pd.read_csv(OUT / f"{name}_{tag}.csv") for name in MODELS], ignore_index=True
            )
            q.to_csv(OUT / f"{tag}.csv", index=False)
