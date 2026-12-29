"""另存探索性检验的所有条件与读数，沿用主比较的场景重抽和分母。"""

import numpy as np
from threadpoolctl import threadpool_limits

import analyze073 as core
import orient073 as orient
import pairs073 as pairs
from analyze073 import SEEDS, ORIG, old, CAL, RULES, SCANNED, save, bootstrap, b

EXTRA = {
    "paired": ["mirror", "pixel", "mirror_fixed", "paired_shift", "paired_move", "proj", "invariant", "md"],
    "mirror_joint": ["mirror", "pixel_joint", "mirror_fixed_joint", "mirror_spread", "proj", "md"],
    "paired_joint": ["paired", "mirror_joint", "pixel_joint", "mirror_fixed_joint", "proj"],
    "pixel_joint": ["pixel", "mirror_joint", "mirror_fixed_joint", "proj"],
    "mirror_oriented": orient.Q["references"] + ["proj"],
}


def everything(seed, original=None):
    p = core.panel(seed, original)
    limits = core.cuts(seed, p)
    extra = []
    for module, reader in ((pairs, pairs.read_pair), (orient, orient.read_direction)):
        module.fixed()
        meta = module.check_cal(seed)
        names = meta["names"]
        b.check(not set(names) & set(limits["fixed"]), "name collision")
        for tag, obs in p.items():
            values = reader(seed, tag)
            obs.update(values)
        for label, name in RULES.items():
            limits[label].update(meta["limits"][name])
        for rule, rate in SCANNED.items():
            normal = p["normal"]
            k = int(rate * len(normal["ids"]))
            limits[rule].update({m: float(np.sort(normal[m])[-1 - k]) for m in names})
        extra.extend(names)
    return p, limits, extra


def nonlinearity(seed, p, limits):
    rows = []
    for tag, obs in p.items():
        if tag in CAL:
            continue
        for m in pairs.allowed()[1]:
            full = obs[m]
            den = obs[m + "_spread"]
            err = obs[m + "_error"]
            rows.append(
                dict(
                    group=tag,
                    method=m,
                    n=len(full),
                    seed=seed,
                    full=np.median(full),
                    spread=np.median(den),
                    median_ratio=np.median(full / den),
                    error=np.median(err),
                    nonlinearity=np.median(np.sqrt(err / np.maximum(full, pairs.U["eps"]))),
                    fixed_hit=int((obs[m + "_joint"] > limits["fixed"][m + "_joint"]).sum()),
                )
            )
    return rows


def main():
    prev = old.available(ORIG, False)
    all_rows = []
    effects = []
    for seed in SEEDS:
        p, lm, names = everything(seed, prev)
        use = {r: {k: w[k] for k in names} for r, w in lm.items()}
        all_rows.extend(core.detail(seed, p, use))
        effects += nonlinearity(seed, p, lm)
        if seed == SEEDS[0]:
            comparisons = {k: v for k, v in EXTRA.items() if k in names}
            save(bootstrap(p, lm, comparisons), "extra_intervals")
    save(effects, "nonlinearity")
    d = save(all_rows, "extra_detail")
    s = save(old.summary(d), "extra_summary")
    cols = ["method", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS, "mistakes"]
    for rule in ("fixed", "same_fp"):
        print(rule)
        print(s[(s.seed == SEEDS[0]) & (s.rule == rule)][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
