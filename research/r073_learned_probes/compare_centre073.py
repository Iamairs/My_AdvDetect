"""复核 L 的计数并配对比较同一网络的反射与填入中心。"""

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import audit073 as audit
import panels073 as full
from panels073 import core, old, save, b, V, E, REPORT
import centre073 as L
from centre073 import COMPARISONS, SEEDS, NAMES, CAL


def panel(seed, ref):
    p, lim = full.panel(seed, ref)
    cfg = b.read(L.files(seed)[1])
    stats = torch.load(L.files(seed)[0], map_location="cpu", weights_only=True)
    for tag, q in p.items():
        r = L.load(seed, tag)
        np.testing.assert_array_equal(r["z"], q["z"])
        check = L.joined(r, stats)
        for k in L.OP:
            name = k + "_center"
            np.testing.assert_allclose(
                r[name], np.mean(r[name + "_delta"].astype(float) ** 2, axis=1), rtol=1e-5, atol=1e-10
            )
            pair = name + "_score_joint"
            np.testing.assert_allclose(r[pair], check[pair], rtol=1e-11)
        q.update(r)
    for rule, tag in core.RULES.items():
        lim[rule].update(cfg["limits"][tag])
    for rule, alpha in core.SCANNED.items():
        lim[rule].update({k: full.threshold(p["normal"][k], alpha) for k in NAMES})
    lim.update(full.restricted(p, lim["fixed"]))
    n_cal = audit.check_ranks(p, cfg["limits"])
    for rule in lim.keys() & {"same_fp", "same_fp1", "guard", "all5"}:
        for k in NAMES:
            b.check(audit.independent_threshold(p, k, rule) == lim[rule][k], "L threshold")
    return p, lim, n_cal


def audit_detail(seed, p, limits):
    cuts = {r: {k: lm[k] for k in NAMES} for r, lm in limits.items()}
    rows = core.detail(seed, p, cuts)
    auc_count = 0
    base = p["normal"]
    for v in rows:
        u, sel = audit.masks(p, v["group"])
        m = v["method"]
        x = u[m][sel]
        positive = int(np.count_nonzero(x > cuts[v["rule"]][m]))
        b.check(positive == v["k"] and len(x) == v["n"], "independent hit count")
        if v["rule"] == "fixed" and "auroc" in v:
            for column, control in [("auroc", base[m]), ("auc_mistake", base[m][base["pred"] != base["label"]])]:
                b.check(abs(v[column] - audit.score_auc(x, control)) < 1e-12, "L AUC")
            auc_count += 1
    return rows, auc_count


def paired(p, lim):
    # Reflection minus centre. The original and its variants stay together in all resamples.
    rng = np.random.default_rng(V["paired_scene_seed"])
    scenes = np.unique(p["normal"]["scene"])
    w = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=E["bootstrap"]["count"]).astype(
        np.int16
    )
    weights = {k: w[:, np.searchsorted(scenes, v["scene"])] for k, v in p.items() if k not in CAL}
    groups = {**old.GROUPS, **{k: [k] for k in old.CONTROLS + old.DIRECT}}
    samples = {}
    tags = old.DIRECT + sum(old.TRANSFER.values(), []) + old.CONTROLS
    for key in [*NAMES, *COMPARISONS.values()]:
        q = full.weighted_order(p["normal"][key], weights["normal"], V["normal_rate"])
        guard = [full.weighted_order(p[k][key], weights[k], V["control_rate"]) for k in V["guard_controls"]]
        for r, z in [
            ("fixed", np.full(len(w), lim["fixed"][key])),
            ("same_fp", q),
            ("guard", np.maximum.reduce([q, *guard])),
        ]:
            series = {t: full.sampled_rates(p[t][key], weights[t], z) for t in tags}
            points = {t: float((p[t][key] > lim[r][key]).mean()) for t in tags}
            for g, items in groups.items():
                samples[key, r, g] = (
                    np.mean([points[t] for t in items]),
                    np.mean([series[t] for t in items], axis=0),
                )
    rows = []
    for new, existing in COMPARISONS.items():
        for rule in ["fixed", "same_fp", "guard"]:
            for group in groups:
                a, x = samples[existing, rule, group]
                c, y = samples[new, rule, group]
                low, high = np.nanpercentile(x - y, [2.5, 97.5])
                rows.append(
                    dict(
                        method=existing,
                        control=new,
                        rule=rule,
                        group=group,
                        reflection=a,
                        centre=c,
                        advantage=a - c,
                        lo=low,
                        hi=high,
                        valid=int(np.isfinite(x - y).sum()),
                    )
                )
    save(rows, "centre_paired")


def storage(p, lim):
    rows = []
    for key in NAMES:
        for tag in old.STORAGE:
            q = p[tag]
            src = p[tag.split("__")[1]]
            ids, i, j = np.intersect1d(q["ids"], src["ids"], return_indices=True)
            b.check(len(ids) == len(q["ids"]), "paired storage")
            a = src[key][j] > lim["fixed"][key]
            c = q[key][i] > lim["fixed"][key]
            rows.append(
                dict(
                    method=key,
                    group=tag,
                    n=len(ids),
                    before=len(src[key]),
                    original_hit=int(a.sum()),
                    rounded_hit=int(c.sum()),
                    removed=int((a & ~c).sum()),
                    new=int((~a & c).sum()),
                )
            )
    save(rows, "centre_storage")


def motion(p, lim):
    rows = []
    for k, ref in COMPARISONS.items():
        root = ref.removesuffix("_score_joint")
        for tag, u in p.items():
            if tag in CAL:
                continue
            for key, op in [(ref, root), (k, root + "_center")]:
                hit = u[key] > lim["fixed"][key]
                after = u[op + "_after"].reshape(-1)
                still = after != u["label"]
                rows.append(
                    dict(
                        group=tag,
                        method=key,
                        n=len(hit),
                        alarm=int(hit.sum()),
                        wrong=int(still.sum()),
                        hit_wrong=int((hit & still).sum()),
                        movement=float(np.median(np.sqrt(u[op + "_move"]))),
                        response=float(np.median(u[op])),
                    )
                )
    save(rows, "centre_motion")


def main():
    freeze = L.fixed()
    full_lock = full.locks()
    ref = old.available(L.ORIG, False)
    count = {}
    data = []
    for seed in SEEDS:
        p, lm, ncal = panel(seed, ref)
        rows, nauc = audit_detail(seed, p, lm)
        data.extend(rows)
        count[str(seed)] = dict(counts=len(rows), auroc=nauc, thresholds=ncal)
        if seed == SEEDS[0]:
            paired(p, lm)
            storage(p, lm)
            motion(p, lm)
        print(seed, count[str(seed)], flush=True)
    detail = save(data, "centre_detail")
    out = save(old.summary(detail), "centre_summary")
    b.check(L.fixed() == freeze and full.locks() == full_lock, "frozen methods")
    files = {
        k: b.digest(REPORT / ("centre_" + k + ".csv"))
        for k in ("detail", "summary", "storage", "motion", "paired")
    }
    b.write(REPORT / "centre_audit.json", dict(data=count, freeze=freeze, files=files))
    z = out[(out.seed == SEEDS[0]) & out.rule.isin(["fixed", "guard", "same_fp"])]
    print(
        z[["method", "rule", "auc_direct8", "direct8", *old.TRANSFER, *old.CONTROLS]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
