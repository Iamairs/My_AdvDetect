"""从三层特征独立抽查近邻和分数。逐组重新数报警，用秩统计量复查 AUROC。"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

import measure072 as m
from measure072 import s, f, a, DEST, OUT, check, read, write, digest

SPEC = s.E["verification"]


def check_reports():
    meta = read(DEST / "audit.json")
    check(
        meta["source"] == digest(OUT / "scored.json") and meta["statistics"] == digest(Path(m.__file__)),
        "reports",
    )
    check(meta["freeze"] == digest(s.FROZEN), "frozen")
    check(
        meta["supplement"] == digest(m.extra.STAMP) and meta["extra_freeze"] == digest(m.extra.FROZEN),
        "supplement",
    )
    frames = {}
    for name, entry in meta["files"].items():
        path = DEST / name
        check(digest(path) == entry["sha"], name)
        frames[path.stem] = pd.read_csv(path, encoding="utf-8", float_precision="round_trip")
        check(len(frames[path.stem]) == entry["rows"], "shape")
    return frames


def independently_project(bank, training, idx, queries):
    results = []
    for layer in range(3):
        x = training[f"x{layer}"].astype(float)
        fit = x[idx] if bank.family in ("old512", "refit") else f.get("train")[f"x{layer}"].astype(float)
        center = fit.mean(axis=0)
        # Eigenvectors of the covariance reproduce the original SVD up to signs.
        dx = fit - center
        cov = dx.T @ dx / len(fit)
        values, axes = np.linalg.eigh(cov)
        transform = axes[:, -32:] / np.maximum(1e-5, np.sqrt(values[-32:]))
        both = np.vstack([x[idx], queries[f"x{layer}"]])
        results.append((both - center) @ transform)
    return np.split(np.column_stack(results), [len(idx)])


def generate_perms(y, bank):
    groups = [np.where(y == i)[0] for i in range(10)]
    perm = {}
    for seed in sorted({rule.rep for rule in bank.rules()} - {0}):
        rng = np.random.default_rng(seed)
        order = np.arange(len(y))
        for row in groups:
            order[row] = rng.permutation(row)
        perm[seed] = order
    return groups, perm


def recover_one(gallery, refs, point):
    # Explicitly reconstruct the closest vector with the constrained coordinates.
    if refs not in gallery["cache"]:
        x = gallery["x"][list(refs)]
        center = x.mean(0)
        rank = min(3, len(x) - 1)
        basis = svd(x - center, full_matrices=False, lapack_driver="gesvd", check_finite=False)[2][:rank]
        limit = 2 * np.std((x - center) @ basis.T, ddof=1, axis=0) if rank else np.empty(0)
        gallery["cache"][refs] = (center, basis, limit)
    center, basis, limit = gallery["cache"][refs]
    allowed = np.clip(basis @ (point - center), -limit, limit)
    return np.mean((point - (center + allowed @ basis)) ** 2)


def check_examples(bank, lock, scores, cal, queries, examples):
    info = lock["config"][bank.key]
    data = f.get("original512" if bank.family.startswith("old") else "train")
    idx = bank.rows(data["label"])
    check(info["rows"] == f.z.hash_array(idx), "sample selection")
    y, az = data["label"][idx], data["az"][idx]
    x, z = independently_project(bank, data, idx, queries)
    gallery = dict(x=x, cache={})
    by_class, perm = generate_perms(y, bank)
    grid_counts = []
    for pool in by_class:
        dist = np.abs(az[pool, None] - np.arange(0, 360, 5)[None, :])
        count = np.sum(np.minimum(dist, 360 - dist) <= 20, axis=0)
        grid_counts.extend(np.minimum(len(pool), np.clip(count, 4, 32)))
    typical = round(float(np.median(grid_counts)))
    check(typical == info["typical"], "median")
    nc = SPEC["per_group"]
    groups = []
    for i, (pred, angle) in enumerate(zip(queries["pred"], queries["az"], strict=True)):
        pool = by_class[pred]
        distance = np.abs(np.round((az - angle) * 1_000_000).astype(np.int64))
        real = np.minimum(distance, 360_000_000 - distance) / 1e6
        center = (5 * round(angle / 5)) % 360
        grid = np.abs((center - az + 180) % 360 - 180)
        groups.append((pool, real, center, grid, z[i]))
    maximum = 0
    verified = 0
    for rule in bank.rules():
        uid = m.key(bank, rule)
        expected = np.concatenate([cal[uid][examples[:nc]], scores[rule.key][examples[nc:], 0]])
        calculated = []
        chosen_geometry = []
        for pool, real, center, grid, point in groups:
            order = grid if rule.bias == 0 else np.abs(((center + rule.bias) % 360 - az + 180) % 360 - 180)
            eligible = pool[real[pool] >= rule.gap]
            if rule.kind == "random_drop":
                removed = len(pool) - len(eligible)
                eligible = np.setdiff1d(pool, perm[rule.rep][pool][:removed])
            ranked = eligible[np.argsort(order[eligible], kind="stable")]
            k = rule.arg
            if rule.kind in ("tight", "adaptive"):
                k = min(32, max(1 if rule.kind == "tight" else 4, int(np.sum(order[ranked] <= rule.arg))))
            elif rule.kind == "all":
                k = len(pool)
            elif rule.kind == "typical":
                k = typical
            picked = ranked[:k]
            if rule.kind == "shuffle":
                picked = perm[rule.rep][picked]
            chosen_geometry.append((len(picked), real[picked].min(), real[picked].max(), grid[picked].max()))
            calculated.append(recover_one(gallery, tuple(sorted(picked.tolist())), point))
        np.testing.assert_allclose(
            chosen_geometry[nc:], scores[rule.key][examples[nc:], 1:], rtol=0, atol=1e-9, err_msg=uid
        )
        np.testing.assert_allclose(calculated, expected, rtol=SPEC["rtol"], atol=SPEC["atol"], err_msg=uid)
        maximum = max(maximum, float(np.max(abs(expected - calculated))))
        verified += len(expected)
    return verified, maximum


def audit():
    meta, lock, panel = m.read_source()
    frames = check_reports()
    sums = frames["summary"].set_index(["id", "mode"], verify_integrity=True)
    detail = frames["detail"].set_index(["id", "tag"], verify_integrity=True)
    cal = f.unpack(s.CAL, s.input_signature())
    cal.update(f.unpack(m.extra.CAL, m.extra.signature()))
    check(set(cal) == set(lock["limits"]), "threshold keys")
    sizes = meta["sizes"]
    rng = np.random.default_rng(s.E["bootstrap"]["seed"])
    samples = []
    indexes = []
    offset = 0
    for tag in ["cal", *s.TAGS]:
        feat = f.get(tag)
        group = panel[tag]
        for k in ("ids", "pred"):
            np.testing.assert_array_equal(feat[k], group[k])
        ids = np.sort(rng.choice(len(feat["az"]), SPEC["per_group"], replace=False))
        samples.append({k: feat[k][ids] for k in ("az", "pred", "x0", "x1", "x2")})
        indexes.extend(ids + offset)
        if tag != "cal":
            offset += len(feat["az"])
    queries = {k: np.concatenate([r[k] for r in samples]) for k in samples[0]}
    check(offset == sum(sizes), "sample sizes")
    wrong = panel["normal"]["pred"] != panel["normal"]["label"]
    correct = panel["external"]["pred"] == panel["external"]["label"]
    records = Counter()
    worst = 0
    detail_map = {
        k: dict(zip(m.MODES, values[:-2], strict=True)) | dict(rows=values[-2], auc=values[-1])
        for k, values in zip(detail.index, detail[[*m.MODES, "rows", "auc"]].to_numpy(), strict=True)
    }
    grouped = sums.to_dict(orient="index")
    for j, b in enumerate(m.banks()):
        scores = m.verified_bank(b, meta)
        count, diff = check_examples(b, lock, scores, cal, queries, np.asarray(indexes))
        records["sample_scores"] += count
        worst = max(worst, diff)
        for r in b.rules():
            uid = m.key(b, r)
            column = scores[r.key][:, 0]
            parts = dict(zip(s.TAGS, np.split(column, np.cumsum(sizes)[:-1]), strict=True))
            parts.update(
                mistakes=parts["normal"][wrong],
                correct=parts["normal"][~wrong],
                unseen_correct=parts["external"][correct],
            )
            check(len(cal[uid]) == 324, "cal size")
            fixed = np.partition(cal[uid], [308, 321])[[308, 321]]
            np.testing.assert_array_equal(fixed, lock["limits"][uid])
            records["calibration"] += 2
            cuts = dict(
                fixed=fixed[0],
                strict=fixed[1],
                equal=np.partition(parts["normal"], 448)[448],
                equal1=np.partition(parts["normal"], 467)[467],
            )
            actual = {k: np.sort(v) for k, v in parts.items()}
            area = {t: 100 * a.auc(parts[t], parts["normal"]) for t in s.TESTS}
            if b.family in ("full", "old512") and r == m.K32:
                archive = "aspect" if b.family == "full" else "aspect_512"
                for tag in ["cal", *s.TAGS]:
                    prev = f.l.load_group(tag, panel[tag])[archive]
                    np.testing.assert_allclose(
                        cal[uid] if tag == "cal" else parts[tag], prev, rtol=1e-10, atol=1e-10
                    )
                    records["original_scores"] += len(prev)
            for tag, value in area.items():
                check(abs(value - detail_map[uid, tag]["auc"]) < 1e-9, "AUROC")
                records["auroc"] += 1
            for mode, cut in cuts.items():
                row = grouped[uid, mode]
                check(row["cut"] == cut, "cut")
                hits = {k: len(v) - np.searchsorted(v, cut, side="right") for k, v in actual.items()}
                if mode in ("equal", "equal1"):
                    check(hits["normal"] == (23 if mode == "equal" else 4), "ties")
                for tag, number in hits.items():
                    expected = detail_map[uid, tag]
                    check(number == expected[mode] and expected["rows"] == len(parts[tag]), "raw counts")
                    records["counts"] += 1
                for g, tags in m.GROUPS.items():
                    hit = sum(100 * hits[t] / len(parts[t]) for t in tags) / len(tags)
                    check(
                        abs(hit - row[g]) < 1e-9
                        and abs(sum(area[t] for t in tags) / len(tags) - row["auc_" + g]) < 1e-9,
                        "average",
                    )
                for tag in m.FP:
                    check(abs(100 * hits[tag] / len(parts[tag]) - row[tag]) < 1e-9, tag)
                records["summaries"] += 1
        if j % 25 == 0:
            print(j, b.key, records["sample_scores"], "direct reconstructions", worst, flush=True)
    check(records["summaries"] == len(sums) and records["counts"] == 4 * len(detail), "full audit")
    result = dict(
        script=digest(Path(__file__)),
        audit=digest(DEST / "audit.json"),
        counts=dict(records),
        max_abs=worst,
        examples_per_group=SPEC["per_group"],
    )
    write(DEST / "verified.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        audit()
