"""冻结后作配对解释。这里读取正常对应图及真实标签，输出不进入检测器。"""

import numpy as np
from threadpoolctl import threadpool_limits

from analyze073 import SEEDS, old, panel, cuts, save, frozen
from evaluate073 import groups, matched
from score073 import KEYS


def components(x, orig):
    # Orthonormal 2x2 basis: one DC row and three details, including the checkerboard coordinate.
    delta = (x - orig).astype(np.float64)
    a = delta[:, 0, 0::2, 0::2]
    c = delta[:, 0, 1::2, 0::2]
    e = delta[:, 0, 0::2, 1::2]
    f = delta[:, 0, 1::2, 1::2]

    def energy(t):
        return (t * t).sum(axis=(1, 2))

    total = energy(delta[:, 0])
    dc = energy((a + e + c + f) / 2)
    cross = energy((a - e - c + f) / 2)
    detail = energy((a + e - c - f) / 2) + energy((a - e + c - f) / 2) + cross
    np.testing.assert_allclose(total, dc + detail, rtol=1e-9, atol=1e-13)
    mask = np.indices((64, 64)).sum(axis=0) % 2 == 0
    can_change = energy(mask * (a - e - c + f) / 2)
    den = np.maximum(total, 1e-20)
    return dict(
        pixel_rms=255 * np.sqrt(total / (128 * 128)),
        detail=detail / den,
        checkers=cross / den,
        in_axis=can_change / den,
        maximum=np.abs(delta).max(axis=(1, 2, 3)) * 255,
    )


def margin(p):
    v = np.sort(p["z"], axis=1)
    return v[:, -1] - v[:, -2]


def cosine(a, b):
    dots = (a * b).sum(1)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return dots / np.maximum(norms, 1e-20)


def stats(p, index, base, px, key, cut, mask):
    after = p[key + "_after"][mask]
    hit = p[key][mask] > cut
    same = (after == p["pred"][mask, None]).all(1)
    restored = (after == p["label"][mask, None]).any(1)
    total = dict(
        n=int(mask.sum()),
        alarm=int(hit.sum()),
        unchanged=int(same.sum()),
        same_hit=int((hit & same).sum()),
        restored=int(restored.sum()),
        restored_hit=int((hit & restored).sum()),
        never_correct_hit=int((hit & ~restored).sum()),
        margin=float(np.median(margin(p)[mask])),
        response=float(np.median(p[key][mask])),
        motion_rms=float(np.median(np.sqrt(p[key + "_move"][mask]))),
    )
    if index is not None:
        base_id = index[mask]
        orig = base["signed"][base_id].astype(np.float64)
        moved = p["signed"][mask].astype(np.float64)
        shift = orig - moved
        probe = p[key + "_delta"][mask].astype(np.float64)
        before = base[key][base_id]
        fractions = {k: float(np.median(u[mask])) for k, u in px.items()}
        total.update(
            **fractions,
            original_hit=int((before > cut).sum()),
            newly_flagged=int(((before <= cut) & hit).sum()),
            base_margin=float(np.median(margin(base)[base_id])),
            base_response=float(np.median(before)),
            feature_rms=float(np.median(np.sqrt(np.mean(shift**2, axis=1)))),
            relative=float(np.median(p[key][mask] / np.maximum(before, 1e-12))),
            toward_clean=float(np.median(cosine(probe, shift))),
            projected_fraction=float(np.median((probe * shift).sum(1) / np.maximum((shift**2).sum(1), 1e-12))),
            motion_ratio=float(
                np.median(np.sqrt(p[key + "_move"][mask] / np.maximum(base[key + "_move"][base_id], 1e-12)))
            ),
        )
    return total


def main():
    frozen()
    from base057 import source

    d = source()
    normal = d.clean("normal")
    seed = SEEDS[0]
    ref = old.available(seed=old.SEEDS[0], partial=False)
    p = panel(seed, ref)
    cuts5 = cuts(seed, p)["fixed"]
    inputs = {}
    rows = []
    base = p["normal"]
    for tag in groups(seed):
        v = p[tag]
        idx = None
        if tag not in ("normal", "external"):
            idx = old.paired(v, base)
            x, _ = matched(d, normal, tag, ref[tag])
            inputs[tag] = components(x, normal[v["ids"]])
        for key in KEYS:
            m = np.ones(len(v["ids"]), dtype=bool)
            rows.append(dict(group=tag, method=key, **stats(v, idx, base, inputs.get(tag), key, cuts5[key], m)))
    s = save(rows, "diagnosis")
    paired = []
    for model, tags in old.TRANSFER.items():
        for tag, direct in zip(tags, old.DIRECT[:6]):
            left, right = p[direct], p[tag]
            ids, li, ri = np.intersect1d(left["ids"], right["ids"], return_indices=True)
            np.testing.assert_array_equal(left["ids"][li], ids)
            np.testing.assert_array_equal(right["ids"][ri], ids)
            for group, use in [
                ("both", np.ones(len(ids), bool)),
                ("same_class", left["pred"][li] == right["pred"][ri]),
            ]:
                if not use.any():
                    continue
                for method in ("mirror", "pixel", "mirror_fixed", "old", "turn", "hidden"):
                    t = cuts5[method]
                    a = left[method][li[use]] > t
                    c = right[method][ri[use]] > t
                    overlap = dict(
                        n_pair=int(use.sum()),
                        only_direct=int((a & ~c).sum()),
                        only_transfer=int((c & ~a).sum()),
                        both=int((a & c).sum()),
                        direct_larger=int((left[method][li[use]] > right[method][ri[use]]).sum()),
                    )
                    for role in (direct, tag):
                        v = p[role]
                        mask = np.isin(v["ids"], ids[use])
                        row = stats(v, old.paired(v, base), base, inputs[role], method, t, mask)
                        paired.append(
                            dict(
                                method=method,
                                source=model,
                                condition=direct,
                                group=role,
                                subset=group,
                                **overlap,
                                **row,
                            )
                        )
    save(paired, "common_inputs")
    print(
        s[s.method == "mirror"][
            [
                "group",
                "n",
                "alarm",
                "unchanged",
                "same_hit",
                "never_correct_hit",
                "margin",
                "pixel_rms",
                "detail",
                "in_axis",
                "toward_clean",
                "motion_rms",
                "response",
                "relative",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
