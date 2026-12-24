"""Recompute primary matches, working points, and same-type generalization diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from measure import OUT, OLD, P, LEVELS, HERE, read, require, digest, inputs
from followup import F, load_bank


def table(name):
    return pd.read_csv(OUT / (name + ".csv"), encoding="utf-8", float_precision="round_trip")


def verify_pairs(model, ctx, data, counts):
    normal = ctx["role"] == "normal"
    folder = OLD / "observations" / model
    with np.load(folder / "normal.npz") as f:
        x = [f[k].astype(float) for k in LEVELS]
    a = np.rint(ctx["az"][normal] * 10**6).astype(np.int64)
    deg = np.abs(a[:, None] - a)
    deg = np.minimum(deg, 360 * 10**6 - deg) / 10**6
    y = data.label.to_numpy()
    serial = pd.factorize(data.target_serial)[0]
    scene = pd.factorize(data.parent_scene)[0]
    pool = ((y[:, None] == y) & (serial[:, None] == serial) & (scene[:, None] != scene)
            & (deg > 0) & (deg <= P["angle_deg"]))
    i, j = np.nonzero(pool)
    err = np.full(pool.shape, np.inf)
    err[i, j] = np.linalg.norm(x[0][i] - x[0][j], axis=1)
    records = pd.read_csv(OUT / f"{model}.csv.gz", encoding="utf-8")
    main = records[records.test == "main"]
    require(len(records) == counts.n.sum(), "all pair counts")
    for tag in P["conditions"]:
        test = ctx["role"] == tag
        ok = ctx["success"][test]
        ids = ctx["ids"][test][ok]
        with np.load(folder / (tag + ".npz")) as batch:
            b = [batch[k][ok].astype(float) for k in LEVELS]
        d = np.linalg.norm(x[0][ids] - b[0], axis=1)
        dist = np.maximum(err[ids]/d[:, None], d[:, None]/err[ids])
        best = dist.argmin(axis=1)
        eligible = dist.min(axis=1) <= P["max_ratio"]
        g = main[main.attack == tag]
        ai, ci = ids[eligible], best[eligible]
        require(np.array_equal(ai, g.anchor) and np.array_equal(ci, g.control), tag)
        for k, base, alt in zip(LEVELS, x, b):
            ratio = (np.linalg.norm(base[ai] - alt[eligible], axis=1)
                     / np.linalg.norm(base[ai] - base[ci], axis=1))
            require(np.allclose(ratio, g["ratio_" + k], rtol=1e-10), k)
        require(np.array_equal(g.win, g.ratio_late > 1), "direction")
        require(len(g) == counts.loc[("main", tag), "n"], "matched count")
    return records


def verify_scores(model, ctx):
    result = {}
    for label in ("single", "retrieval"):
        stats = table(label)
        entries = stats[stats.model == model]
        lines = table("thresholds" if label == "single" else "retrieval_thresholds")
        with np.load(OUT/f"{model}_{label}.npz") as scores:
            for key in scores.files:
                value = scores[key]
                flag = np.zeros(len(value), bool)
                for k in range(F["folds"]):
                    cal = (ctx["role"] == "normal") & (ctx["fold"] == k)
                    idx = (k-1) % F["folds"]
                    mask = ctx["fold"] == idx
                    n = int(np.ceil((cal.sum()+1)*(1-F["fpr"]))) - 1
                    lim = np.partition(value[cal], n)[n]
                    ref = lines[(lines.method == key) & (lines.model == model) & (lines.fold == idx)]
                    require(lim == ref.threshold.item(), "threshold")
                    flag[mask] = value[mask] > lim
                for row in entries[entries.method == key].itertuples():
                    mask = ctx["role"] == row.group
                    if row.group in P["conditions"]:
                        mask &= ctx["success"]
                    if row.group == "natural_errors":
                        mask = (ctx["role"] == "normal") & (ctx["label"] != ctx["pred"])
                    require(mask.sum() == row.n and flag[mask].sum() == row.alarm, row)
                result[key] = flag
    return result


def vehicle_check(model, ctx, flags, stamp):
    # Match a new vehicle to normal SOC of same class and similar angle, in the same fold.
    cls, fold, az = ctx["label"], ctx["fold"], ctx["az"]
    pred = ctx["pred"]
    bank_label = load_bank(model, stamp)[1]
    ids = np.load(OUT / f"{model}_retrieval_ids.npz")["angle"][:, 0]
    good = bank_label[ids] == cls
    result = []
    for correct in (False, True):
        ok = (pred == cls) if correct else np.ones(len(cls), bool)
        src = np.flatnonzero((ctx["role"] == "normal") & ok)
        query = np.flatnonzero((ctx["role"] == "external") & ok)
        diff = np.abs((az[query, None] - az[src] + 180) % 360 - 180)
        diff = diff.round(6)
        diff[(cls[query, None] != cls[src]) | (fold[query, None] != fold[src])
             | (ctx["scene"][query, None] == ctx["scene"][src])] = np.inf
        keep = diff.min(axis=1) <= min(P["angles_check"])
        match = src[diff.argmin(axis=1)[keep]]
        for group, loc in (("soc", match), ("external", query[keep])):
            fail = flags["angle_class"][loc]
            result.append(dict(model=model, filter="correct" if correct else "all", group=group,
                               base=len(query), n=len(loc), unique=len(np.unique(loc)),
                               support=good[loc].mean(), alarms=fail.sum(),
                               wrong_support_alarm=(~good[loc] & fail).sum(),
                               **{k: flags[k][loc].mean() for k in
                                  ["original","ratio","late","angle_class","angle_late"]}))
    return result


def main():
    meta = read(OUT / "retrieval.json")
    for key, file in [("code","measure.py"), ("code_followup","followup.py"),
                      ("code_retrieval","retrieval.py"), ("config","protocol.yaml"),
                      ("followup","followup.yaml"), ("retrieval","retrieval.yaml")]:
        require(digest(HERE/file) == meta[key], key)
    df = table("conditions")
    data, counts = inputs()
    frames, vehicle = [], []
    for model in P["models"]:
        ctx = dict(np.load(OLD/model/"context.npz"))
        stats = df[df.model == model].set_index(["test", "attack"])
        for attack in P["conditions"]:
            require(stats.loc[("main", attack), "base"] == counts.loc[(model, attack), "pos"],
                    "success denominator")
        frames.append(verify_pairs(model, ctx, data, stats))
        flags = verify_scores(model, ctx)
        vehicle.extend(vehicle_check(model, ctx, flags, meta["source"][model]))
    pd.DataFrame(vehicle).to_csv(OUT/"vehicle.csv", index=False, encoding="utf-8")
    q = pd.concat(frames, ignore_index=True)
    q["kind"] = q.attack.str.replace(r"^.*_(\d+)_255$", r"\1/255", regex=True)
    m = q[q.test == "main"]
    for g in ["kind", "vehicle", "model", "fold"]:
        m.groupby(g).agg(n=("win","size"), larger=("win","sum"), rate=("win","mean"),
                         early=("ratio_early","median"), middle=("ratio_middle","median"),
                         late=("ratio_late","median"), early_mid=("early_mid","median"),
                         mid_late=("mid_late","median")).to_csv(OUT/f"by_{g}.csv", encoding="utf-8")
    near_far = m.merge(q[q.test == "distant"], on=["model","attack","anchor"], suffixes=("","_far"),
                       validate="one_to_one")
    near_far.groupby(["model","kind"]).agg(n=("win","size"), near=("win","mean"),
        far=("win_far","mean"), near_ratio=("ratio_late","median"),
        far_ratio=("ratio_late_far","median")).to_csv(OUT/"near_far.csv", encoding="utf-8")
    # One draw resamples anchor scenes, preserving dependencies across attacks and models.
    # Matching fixed: this does not resample the reference side.
    rng = np.random.default_rng(P["seed"])
    sample = m.groupby("scene").win.agg(["sum","size"]).to_numpy()
    draw = rng.integers(len(sample), size=(P["scene_draws"], len(sample)))
    num, den = sample[draw].sum(1).T
    report = dict(matches=len(m), anchors=m.anchor.nunique(), wins=int(m.win.sum()),
                  scenes=len(sample), conditional_interval=np.quantile(num/den, [.025,.975]).tolist(),
                  common=len(near_far), near=near_far.win.mean(), far=near_far.win_far.mean(),
                  decisions=len(table("single"))+len(table("retrieval")),
                  thresholds=len(table("thresholds"))+len(table("retrieval_thresholds")),
                  verify=digest(Path(__file__)))
    (OUT / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
