"""Control class, angle and fold when auditing generalization to additional vehicles."""

import numpy as np
import pandas as pd
import yaml
from common import OUT, MODELS, HERE, require, split, circular, read_json, verified, sha
from decision import fold_array
from evaluate import inputs, pct
from geometry import local, locals_for_grid
from self_reference import assemble, infer
from threadpoolctl import threadpool_limits

CFG = yaml.safe_load((HERE / "conditional.yaml").read_text("utf8"))


def pairs(meta, ev):
    f = fold_array(len(ev["label"]), split(ev["scene"]))
    indices = []
    for row in meta:
        keep = (ev["label"] == row["idx"]) & (ev["scene"] != row["scene"]) & (f == row["fold"])
        gap = circular(ev["az"], row["az"])
        found = np.flatnonzero(keep & (gap <= CFG["angle_tolerance"]))
        indices.append(found[gap[found].argmin()] if len(found) else -1)
    return np.array(indices)


def audit(name):
    ev, s, info, ids, roles, ok, success = inputs(name)
    src, bank, _, keep, _ = verified(name)
    metadata = read_json(OUT / "unseen_serials.json")
    idx = pairs(metadata, ev)
    ext = np.flatnonzero(idx >= 0)
    ref = idx[ext]
    tag = np.array([r["label"] for r in metadata])
    truth = np.array([r["idx"] for r in metadata])
    scene = np.array([r["scene"] for r in metadata])
    serial = np.array([r["serial"] for r in metadata])
    angle = np.array([r["az"] for r in metadata])
    ext_f = np.array([r["fold"] for r in metadata])
    parts = split(ev["scene"])
    require(
        np.all(ev["label"][ref] == truth[ext]) and np.all(ev["scene"][ref] != scene[ext]), "pairs"
    )
    require(np.all(fold_array(len(ok), parts)[ref] == ext_f[ext]), "same calibration")
    z, flags, (param, cut, _, _) = assemble(s, ids, parts, len(ok))
    raw = OUT / "controls" / name / "external.npz"
    require(sha(raw) == read_json(raw.with_suffix(".json"))["sha256"], raw)
    d = dict(np.load(raw))
    v, view_flags = infer(d, ext_f, param, cut)
    file = OUT / f"{name}_external_features.npz"
    require(sha(file) == read_json(file.with_suffix(".json"))["sha256"], file)
    feats = dict(np.load(file))
    order = np.argsort(-feats["logits"], axis=1, kind="stable")
    good = order[:, 0] == truth
    recall = (order[:, :2] == truth[:, None]).any(1)
    table, _ = locals_for_grid(bank, src["train_scene"][keep])
    x = [feats[f"x{j}"] for j in range(3)]
    true = local(table, x, truth[:, None], angle)
    deploy = local(table, x, order[:, :2], angle)
    with np.load(OUT / f"{name}_axis.npz") as a:
        for key in ("original", "estimated", "axis", "axis_plus_supplied"):
            view_flags[key] = a[key + "_flag"][len(ids) :]
            flags[key] = a[key + "_flag"][: len(ids)]
            v[key] = a[key][len(ids) :]
            z[key] = a[key][: len(ids)]
    require(np.allclose(deploy["soft"], v["original"], atol=1e-5), "scores")
    levels = pd.read_csv(OUT / f"{name}_thresholds.csv", usecols=["original"]).original.to_numpy()
    thresholds = np.array([levels[p[0]] for p in parts])[ext_f]
    require(np.array_equal(v["original"] > thresholds, view_flags["original"]), "decision")
    fixed = true["soft"] > thresholds
    trial = view_flags["original"]
    best = deploy["layers"][np.arange(len(good)), deploy["second"]]
    alt = true["layers"][:, 0]
    result = []
    check = []
    for group, select in [
        ("all", np.ones(len(good), bool)),
        ("correct", good),
        ("wrong", ~good),
        ("covered", recall),
        ("absent", ~recall),
        ("BMP2", tag == "BMP2"),
        ("T72", tag == "T72"),
    ]:
        active = trial & select
        check.append(
            dict(
                model=name,
                subset=group,
                n=select.sum(),
                covered=recall[select].sum(),
                fp=active.sum(),
                fpr=pct(trial[select]),
                true_fp=fixed[select].sum(),
                true_fpr=pct(fixed[select]),
                still=(active & fixed).sum(),
                rescued=(active & ~fixed).sum(),
                new=(~trial & select & fixed).sum(),
                dominant_early=(best[active].argmax(1) == 0).sum(),
                dominant_middle=(best[active].argmax(1) == 1).sum(),
                dominant_late=(best[active].argmax(1) == 2).sum(),
                **{"med_real" + str(l): np.median(alt[select, l]) for l in range(3)},
            )
        )
    for label, use in [
        ("all", np.ones(len(ext), bool)),
        ("both_correct", ok[ref] & good[ext]),
        ("both_wrong", ~ok[ref] & ~good[ext]),
        ("BMP2", tag[ext] == "BMP2"),
        ("T72", tag[ext] == "T72"),
    ]:
        i, j = ref[use], ext[use]
        for key in [
            "original",
            "estimated",
            "axis",
            "axis_plus_supplied",
            "self_consensus",
            "deep_and_output",
            "self_plus_bank",
        ]:
            a = flags[key][i]
            b = view_flags[key][j]
            result.append(
                dict(
                    model=name,
                    method=key,
                    subset=label,
                    n=len(j),
                    distinct_soc=len(np.unique(i)),
                    external_serials=len(np.unique(serial[j])),
                    med_gap=np.median(circular(ev["az"][i], angle[j])) if len(j) else np.nan,
                    soc_fp=a.sum(),
                    ext_fp=b.sum(),
                    soc_fpr=pct(a),
                    ext_fpr=pct(b),
                    gained=(~a & b).sum(),
                    lost=(a & ~b).sum(),
                    median_change=np.median(v[key][j] - z[key][i]) if len(j) else np.nan,
                )
            )
    pd.DataFrame(
        dict(
            external=ext,
            soc=ref,
            label=tag[ext],
            serial=serial[ext],
            angle_external=angle[ext],
            angle_soc=ev["az"][ref],
            soc_ok=ok[ref],
            ext_ok=good[ext],
            fold=ext_f[ext],
        )
    ).to_csv(OUT / f"{name}_vehicle_pairs.csv", index=False)
    return result, check


if __name__ == "__main__":
    with threadpool_limits(1):
        studies = [audit(name) for name in MODELS]
    for file, blocks in zip(["vehicles", "vehicle_reference"], zip(*studies)):
        q = pd.DataFrame([r for g in blocks for r in g])
        q.to_csv(OUT / f"{file}.csv", index=False)
        if file == "vehicles":
            print(
                q[q.method.isin(["original", "self_consensus"])]
                .groupby(["subset", "method"])[["n", "distinct_soc", "soc_fpr", "ext_fpr"]]
                .mean()
                .round(3)
                .to_string()
            )
        else:
            print(
                q[q.subset == "all"][
                    [
                        "model",
                        "n",
                        "fp",
                        "fpr",
                        "true_fpr",
                        "still",
                        "rescued",
                        "new",
                        "dominant_early",
                        "dominant_middle",
                        "dominant_late",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
