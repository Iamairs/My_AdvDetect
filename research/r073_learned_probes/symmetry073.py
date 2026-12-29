"""M. 同一网络的两个端点与不动点。只重读冻结特征，先按普通图固定阈值。"""

import numpy as np
import yaml
from threadpoolctl import threadpool_limits
from ops073 import HERE, OUT, base as b
from fit073 import SEEDS, ORIG
from stages071 import stamp, cutoff
import calibrate073 as cal
import measure_h073 as h
import centre073 as L
import panels073 as full
import audit073 as audit
from analyze073 import old, save, REPORT, RULES, SCANNED, detail

CFG = yaml.safe_load((HERE / "symmetry.yaml").read_text(encoding="utf-8"))
DST = OUT / CFG["folder"]
LOCK = DST / "frozen.json"
OP = CFG["operations"]
NAMES = [k + "_symmetry" for k in OP]


def energy(x):
    return np.einsum("ij,ij->i", x, x)


def ratio(reflected, center):
    r = reflected.astype(np.float64)
    c = center.astype(np.float64)
    odd = energy(r)
    even = energy(r - 2 * c)
    total = odd + even
    out = np.divide(odd, total, out=np.full_like(odd, CFG["when_zero"]), where=total > 0)
    # Independent expression in terms of the two endpoint-to-centre vectors.
    div = 2 * (energy(c) + energy(r - c))
    np.testing.assert_allclose(total, div, rtol=2e-13, atol=1e-12)
    b.check(np.isfinite(out).all() and np.all((out >= 0) & (out <= 1)), "ratio")
    return out


def values(a):
    result = {}
    for k in OP:
        end = a[k + "_delta"]
        mid = a[k + "_center_delta"]
        result[k + "_symmetry"] = ratio(end, mid)
        # Reflecting the input a second time should give the exact same scalar.
        q = ratio(-end, mid.astype(np.float64) - end)
        np.testing.assert_allclose(q, result[k + "_symmetry"], rtol=2e-13, atol=1e-14)
    return result


def signature():
    b.check(L.fixed() == CFG["parent"] and OP == L.OP, "L binding")
    return {k: b.digest(HERE / k) for k in ("symmetry.yaml", "symmetry073.py")}


def normal(seed, tag):
    b.check(tag in cal.CAL, "ordinary calibration only")
    a = cal.load(seed, tag)
    for data in (L.load(seed, tag), h.read_result(seed, tag)):
        np.testing.assert_array_equal(a["z"], data["z"])
        a.update(data)
    return values(a)


def freeze():
    before = signature()
    limits = {}
    for seed in SEEDS:
        cuts = {}
        for tag in cal.CAL:
            v = normal(seed, tag)
            for rule, rate in cal.RATES.items():
                cuts[tag + "_" + rule] = {k: cutoff(x, rate) for k, x in v.items()}
        limits[str(seed)] = cuts
    b.check(signature() == before, "M unchanged")
    if not LOCK.exists():
        b.write(LOCK, dict(at=stamp(), signature=before, limits=limits))
    out = b.read(LOCK)
    b.check(out["signature"] == before and out["limits"] == limits, "M freeze")
    return limits, b.digest(LOCK)


def check_table(seed, p, lim):
    rows = detail(seed, p, lim)
    base = p["normal"]
    counts = 0
    for v in rows:
        z, select = audit.masks(p, v["group"])
        k = v["method"]
        x = z[k][select]
        n = int(np.searchsorted(np.sort(x), v["threshold"], side="right"))
        b.check(len(x) == v["n"] and len(x) - n == v["k"], "M count")
        if v["rule"] == "fixed" and "auroc" in v:
            np.testing.assert_allclose(v["auroc"], audit.score_auc(x, base[k]), rtol=0, atol=1e-12)
            neg = base[k][base["pred"] != base["label"]]
            np.testing.assert_allclose(v["auc_mistake"], audit.score_auc(x, neg), rtol=0, atol=1e-12)
            counts += 1
    return rows, counts


def main():
    limits, lock = freeze()
    print("M locked", lock, stamp(), flush=True)
    ref = old.available(ORIG, False)
    data = []
    inventory = {}
    for seed in SEEDS:
        p = {}
        for tag in [*cal.CAL, *L.groups(seed)]:
            v = ref[tag]
            a = cal.load(seed, tag)
            for u in (h.read_result(seed, tag), L.load(seed, tag)):
                np.testing.assert_array_equal(u["z"], v["z"])
                a.update(u)
            p[tag] = {**values(a), **{k: v[k] for k in ("ids", "pred", "label", "scene")}}
        n_cal = audit.check_ranks(p, limits[str(seed)])
        lm = {r: limits[str(seed)][k] for r, k in RULES.items()}
        for r, alpha in SCANNED.items():
            lm[r] = {key: full.threshold(p["normal"][key], alpha) for key in NAMES}
        lm.update(full.restricted(p, lm["fixed"]))
        for r in lm.keys() & {"same_fp", "same_fp1", "guard", "all5"}:
            for k in NAMES:
                b.check(lm[r][k] == audit.independent_threshold(p, k, r), "M order")
        rows, nauc = check_table(seed, p, lm)
        inventory[str(seed)] = dict(auroc=nauc, thresholds=n_cal, counts=len(rows))
        data.extend(rows)
        if seed == SEEDS[0]:
            storage = []
            for t in old.STORAGE:
                a = p[t]
                q = p[t.split("__")[1]]
                ids, i, j = np.intersect1d(a["ids"], q["ids"], return_indices=True)
                b.check(len(ids) == len(a["ids"]), "M storage")
                for key, cut in lm["fixed"].items():
                    x = q[key][j] > cut
                    y = a[key][i] > cut
                    storage.append(
                        dict(
                            method=key,
                            group=t,
                            n=len(ids),
                            before=len(q["ids"]),
                            original_hit=int(x.sum()),
                            rounded_hit=int(y.sum()),
                        )
                    )
            save(storage, "symmetry_storage")
    d = save(data, "symmetry_detail")
    s = save(old.summary(d), "symmetry_summary")
    b.check(signature() == b.read(LOCK)["signature"] and b.digest(LOCK) == lock, "freeze changed")
    files = {k: b.digest(REPORT / ("symmetry_" + k + ".csv")) for k in ("summary", "detail", "storage")}
    b.write(REPORT / "symmetry_audit.json", dict(freeze=lock, data=inventory, files=files))
    z = s[(s.seed == SEEDS[0]) & s.rule.isin(["fixed", "same_fp", "guard"])]
    print(
        z[["method", "rule", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
