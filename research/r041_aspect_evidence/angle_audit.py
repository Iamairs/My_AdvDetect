"""Check whether global coarse-image retrieval is reidentifying a known target."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import (
    P,
    CFG,
    OUT,
    MODELS,
    S,
    ROOT,
    DATA,
    verified,
    read_json,
    require,
    circular,
    weights_from_distance,
)
from evaluate import inputs, family, pct


def run(name):
    ev, scores, info, ids, roles, ok, success = inputs(name)
    src, bank, _, keep, old = verified(name)
    data = read_json(DATA / "conversion_manifest.json")
    labels = {r["png_sha256"]: data["class_to_index"][r["class"]] for r in data["records"]}
    y0 = np.array([labels[key] for key in src["train_hash"][keep]])
    y = ev["label"][ids]
    az = ev["az"][ids]
    m = len(src["cal_angle"])
    with np.load(OUT / f"{name}_views.npz") as pack:
        g = pack["shape"][m:]
        ref = pack["ref"]
    pool = OUT / "controls" / name / "external.npz"
    result = []
    if pool.exists():
        with np.load(pool) as ext:
            meta = read_json(OUT / "unseen_serials.json")
            serial = np.array([r["serial"] for r in meta])
            ae = circular(ext["mode"], np.array([r["az"] for r in meta]))
            for s in np.unique(serial):
                err = ae[serial == s]
                result.append(
                    dict(
                        model=name,
                        condition="unseen",
                        method="mode",
                        subset=s,
                        n=len(err),
                        median=np.median(err),
                        p90=np.quantile(err, 0.9),
                        within15=pct(err <= 15),
                    )
                )
    side = int(ref.shape[1] ** 0.5)
    # Derive complementary layout-only controls. Crops use only the recorded intensities.
    region = np.arange(side) - ((side - 1) / 2)
    central = (np.maximum(abs(region[None, :]), abs(region[:, None])) < side / 4).ravel()
    bins = np.arange(0, 360, CFG["grid"])
    k = S["angular_neighbors"]
    corners = (np.minimum(abs(region[None, :]), abs(region[:, None])) >= side / 3).ravel()
    masks = {
        "full": np.ones_like(central),
        "no_same_class": np.ones_like(central),
        "central": central,
        "outer": ~central,
        "corners": corners,
    }
    for tag, select in masks.items():

        def normalize(z):
            a = z[:, select].copy()
            a -= a.mean(1, keepdims=True)
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), S["eps"])

        refs = normalize(ref)
        indices = []
        dist = []
        for rows in np.array_split(np.arange(len(g)), int(np.ceil(len(g) / 512))):
            gap = 1 - normalize(g[rows]) @ refs.T
            if tag == "no_same_class":
                gap[y[rows, None] == y0[None, :]] = np.inf
            top = np.argpartition(gap, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(gap, top, axis=1)
            rank = d.argsort(1)
            indices.append(np.take_along_axis(top, rank, axis=1))
            dist.append(np.take_along_axis(d, rank, axis=1))
        top = np.vstack(indices)
        w = weights_from_distance(np.vstack(dist))
        same = y0[top[:, 0]] == y
        if tag == "no_same_class":
            require(not same.any(), "class exclusion")
        prob = (
            w[:, :, None]
            * np.exp(
                -0.5 * (circular(bank["az"][top][:, :, None], bins) / S["angle_bandwidth"]) ** 2
            )
        ).sum(1)
        est = bins[prob.argmax(1)]
        if tag == "full":
            require((info["mode"] == est).mean() > 0.999, "retrieval replay")
            est = info["mode"]
        diff = circular(est, az)
        for role, j in roles.items():
            mask = success[j] if role != "normal" else np.ones(len(ok), bool)
            err = diff[j][mask]
            result.append(
                dict(
                    model=name,
                    condition=role,
                    method=tag,
                    subset="SOC",
                    n=len(err),
                    median=np.median(err),
                    p90=np.quantile(err, 0.9),
                    within15=pct(err <= 15),
                    same=pct(same[j][mask]),
                    agreement=pct(est[j][mask] == est[ids[j][mask]]),
                )
            )
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        result = pd.DataFrame(r for name in MODELS for r in run(name))
    result.to_csv(OUT / "angle_audit.csv", index=False)
    print(
        result.groupby(["method", result.condition.eq("normal")])[["median", "within15", "same"]]
        .mean()
        .round(2)
    )
