"""校准场景变动时的阈值波动和同样本消融。所有检测器均已冻结。"""

import numpy as np
from threadpoolctl import threadpool_limits

from panels073 import panel, locks, save, SEEDS, old, b, REPORT, core
from ops073 import E

METHODS = [
    "invariant",
    "proj",
    "md",
    "mirror",
    "sensor",
    "sensor_class_joint",
    "sensor_score_joint",
    "score_state",
    "sensor_score_independent",
    "sensor_repeated",
    "mirror_score_joint",
    "pixel_score_joint",
]


def resample(p, lm):
    rows = []
    subjects = {**old.GROUPS, **{k: [k] for k in old.CONTROLS}}
    for tag, rule in [("cal", "fixed"), ("cal17", "source")]:
        q = p[tag]
        scenes, i = np.unique(q["scene"], return_inverse=True)
        spec = E["bootstrap"]
        rng = np.random.default_rng(spec["seed"])
        weights = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=spec["count"])
        weights = weights[:, i]
        alpha = E["targets"][0]
        ranks = np.ceil((weights.sum(1) + 1) * (1 - alpha)).astype(int)
        for key in METHODS:
            x = q[key]
            order = x.argsort()
            counts = weights[:, order].cumsum(axis=1)
            thresholds = x[order[(counts >= ranks[:, None]).argmax(1)]]
            for j in [0, len(weights) // 2, len(weights) - 1]:
                expanded = np.repeat(x, weights[j])
                b.check(np.sort(expanded)[ranks[j] - 1] == thresholds[j], "calibration resampling")
            cuts = np.r_[lm[rule][key], thresholds]

            def rate(v):
                return 1 - np.searchsorted(np.sort(v), cuts, side="right") / len(v)

            by_group = {k: rate(v[key]) for k, v in p.items() if k not in core.CAL}
            summary = {k: np.mean([by_group[t] for t in names], axis=0) for k, names in subjects.items()}
            summary["threshold"] = cuts
            summary["max_control"] = np.maximum.reduce([by_group[t] for t in old.CONTROLS[1:]])
            for group, v in summary.items():
                lo, median, hi = np.percentile(v[1:], [2.5, 50, 97.5])
                rows.append(
                    dict(
                        method=key, rule=rule, group=group, point=v[0], lo=lo, hi=hi, median=median, n=len(v) - 1
                    )
                )
    save(rows, "cal_sensitivity")


def explanation(p, cuts):
    entries = []
    direct = old.DIRECT
    methods = dict(
        mirror="mirror",
        sensor="sensor",
        sensor_score_joint="sensor",
        sensor_class_joint="sensor",
        sensor_score_independent="sensor",
        sensor_class_independent="sensor",
        sensor_repeated="sensor",
        rank="rank",
        rank_noisy="rank_noisy",
        mirror_score_joint="mirror",
        pixel_score_joint="pixel",
    )
    for rule in ("fixed", "same_fp", "source", "guard"):
        for key, anchor in methods.items():
            for tag, obs in p.items():
                if tag in core.CAL:
                    continue
                pred = obs["pred"]
                after = obs[anchor + "_after"].reshape(len(pred), -1)
                hit = obs[key] > cuts[rule][key]
                same = (after == pred[:, None]).all(1)
                wrong = (after != obs["label"][:, None]).all(1)
                entries.append(
                    dict(
                        method=key,
                        rule=rule,
                        group=tag,
                        n=len(hit),
                        alarm=int(hit.sum()),
                        wrong=int(wrong.sum()),
                        hit_wrong=int((wrong & hit).sum()),
                        same=int(same.sum()),
                        hit_same=int((same & hit).sum()),
                    )
                )
    save(entries, "unchanged")
    rows = []
    for name, cond in old.TRANSFER.items():
        for tag, peer in zip(direct[:6], cond):
            x, y = p[tag], p[peer]
            ids, i, j = np.intersect1d(x["ids"], y["ids"], return_indices=True)
            for rule in ("fixed", "source", "same_fp"):
                for k in METHODS:
                    a = x[k][i] > cuts[rule][k]
                    c = y[k][j] > cuts[rule][k]
                    rows.append(
                        dict(
                            source=name,
                            group=tag,
                            method=k,
                            rule=rule,
                            n=len(ids),
                            left=int(a.sum()),
                            right=int(c.sum()),
                            only_direct=int((a & ~c).sum()),
                            only_other=int((c & ~a).sum()),
                        )
                    )
    save(rows, "transfer_overlap")
    rows = []
    for key in ("sensor_score_joint", "sensor_class_joint"):
        ref = "class_state" if key == "sensor_class_joint" else "score_state"
        for control in [
            ref,
            key.replace("_joint", "_independent"),
            key.replace("_joint", "_change"),
            "md",
            "proj",
            "sensor",
        ]:
            for rule in ("fixed", "same_fp", "guard", "source"):
                for tag, obs in p.items():
                    if tag in core.CAL:
                        continue
                    a = obs[key] > cuts[rule][key]
                    c = obs[control] > cuts[rule][control]
                    rows.append(
                        dict(
                            method=key,
                            reference=control,
                            rule=rule,
                            group=tag,
                            n=len(a),
                            only_joint=int((a & ~c).sum()),
                            only_ref=int((c & ~a).sum()),
                            both=int((a & c).sum()),
                            neither=int((~a & ~c).sum()),
                        )
                    )
    save(rows, "overlap")


def main():
    from panels073 import restricted

    state = locks()
    p, cuts = panel(SEEDS[0])
    cuts.update(restricted(p, cuts["fixed"]))
    resample(p, cuts)
    explanation(p, cuts)
    b.check(state == locks(), "same frozen scores")
    print("Calibration resampling and matched decisions verified", REPORT)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
