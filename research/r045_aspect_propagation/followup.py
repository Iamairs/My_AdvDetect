"""Post-hoc controls and a single-image normal-reference test."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.distance import cdist

from measure import (HERE, OLD, ROOT, OUT, LEVELS, P, read, require, digest, inputs,
                     features, natural_distances, select, compare, summarize)

FILE = HERE / "followup.yaml"
F = yaml.safe_load(FILE.read_text(encoding="utf-8"))


def load_bank(model, stamp):
    prior = yaml.safe_load((ROOT / F["prior_config"]).read_text(encoding="utf-8"))
    base = ROOT / prior["archive"]
    plan = base / "audit/normal_only/frozen.json"
    require(digest(plan) == prior["freeze_hash"], "plan")
    frozen = read(plan)["models"][model]
    source = base / f"build/clean3/{model}_normal.npz"
    require(frozen["checkpoint"] == stamp["checkpoint"] and
            digest(source) == frozen["data_hash"], "reference binding")
    stamp["reference"] = frozen["data_hash"]
    with np.load(source, allow_pickle=False) as b:
        keep = ~np.isin(b["train_scene"], b["cal_scene"])
        require(keep.sum() == F["bank_n"], "reference count")
        return (b["train_angle"][keep], b["train_logits"][keep].argmax(1),
                b["train0"][keep].astype(float), b["train2"][keep].astype(float),
                b["train_scene"][keep])


def ordinary(model, role, stamp):
    path = OLD / model / "normal" / (role + ".npz")
    meta = read(path.with_suffix(".json"))
    spec = ROOT / F["ordinary_config"]
    stress = yaml.safe_load(spec.read_text(encoding="utf-8"))["stress"]
    require(meta["model"] == model and meta["checkpoint"] == stamp["checkpoint"]
            and meta["condition"] == role and meta["sha256"] == digest(path)
            and meta["code"][spec.name] == digest(spec)
            and meta["seed"] == stress["rng"] + stress["conditions"].index(role), path)
    stamp["files"][role] = meta["sha256"]
    with np.load(path, allow_pickle=False) as b:
        return [b[k].astype(float) for k in LEVELS], b["logits"].argmax(1)


def displacements(x, y, ids):
    return np.column_stack([np.sqrt(np.mean((a[ids] - b)**2, axis=1)) for a, b in zip(x, y)])


def controls(model, data, c, ctx, x, y, archives):
    angle, valid, z = natural_distances(data, c, x)
    rows = []
    ids = np.arange(len(data))
    correct = c["label"] == c["pred"]
    for name, (other, pred) in y.items():
        ac = displacements(x, other, ids)
        require(np.isfinite(ac).all() and ac.min() > 0, name)
        # Normal transformation versus another view of the same vehicle.
        _, pos, j, denom, _ = next(select(angle, valid, z, ids, ac, c["pred"],
                                         c["label"], pred, correct))
        g = compare(model, name, data, c, pred, "ordinary", ids, ac, j, pos, z, angle)
        for group, q in [("all", g), ("still_correct", g[g.pred_b == g.label])]:
            rows.append(dict(model=model, change=name, comparison=group,
                             attack="versus_aspect", base=denom if group == "all" else
                             (correct & (pred == c["label"])).sum(), **summarize(q)))
        for attack, ab in archives.items():
            role = ctx["role"] == attack
            i, ok = ctx["ids"][role], ctx["success"][role]
            r = ab[ok] / ac[i[ok]]
            match = (r[:, 0] >= 1/P["max_ratio"]) & (r[:, 0] <= P["max_ratio"])
            v = r[match]
            rows.append(dict(model=model, change=name, comparison="same_input", attack=attack,
                             base=ok.sum(), n=len(v), anchors=len(v),
                             scenes=len(np.unique(c["scene"][i[ok][match]])),
                             ratio_late=np.median(v[:, 2]) if len(v) else np.nan,
                             win=(v[:, 2] > 1).mean() if len(v) else np.nan))
    return rows


def score(bank, az, pred, early, late, shuffle=False):
    theta, labels, e, l, _ = bank
    g = np.random.default_rng(F["shuffle_seed"])
    result = np.empty((len(pred), 2))
    for cls in np.unique(pred):
        train = np.flatnonzero(labels == cls)
        q = np.flatnonzero(pred == cls)
        require(len(train) >= F["shortlist"], cls)
        ref = g.permutation(theta[train]) if shuffle else theta[train]
        diff = np.abs((az[q, None]-ref+180) % 360 - 180)
        subset = np.argsort(diff.round(6), axis=1, kind="stable")[:, :F["shortlist"]]
        dist = cdist(early[q], e[train]) / np.sqrt(e.shape[1])
        dist = np.take_along_axis(dist, subset, axis=1)
        idx = np.argsort(dist, axis=1, kind="stable")[:, :F["neighbors"]]
        ids = train[np.take_along_axis(subset, idx, axis=1)]
        d0 = np.take_along_axis(dist, idx, axis=1)
        d2 = np.sqrt(np.mean((late[q, None] - l[ids])**2, axis=2))
        require(np.all(d0 > 0), "zero reference distance")
        result[q] = np.column_stack([np.median(d2/d0, axis=1), np.median(d2, axis=1)])
    return result.T


def evaluate(model, ctx, scores, suffix="single"):
    normal = ctx["role"] == "normal"
    external = ctx["role"] == "external"
    label, pred = ctx["label"], ctx["pred"]
    groups = {a: (ctx["role"] == a) & ctx["success"] for a in P["conditions"]}
    groups.update(normal=normal, external=external, natural_errors=normal & (label != pred))
    rows, limits, saved = [], [], {}
    for method, value in scores.items():
        require(np.isfinite(value).all(), method)
        flag = np.zeros(len(value), dtype=bool)
        for fold in range(F["folds"]):
            cal = normal & (ctx["fold"] == (fold+1) % F["folds"])
            test = ctx["fold"] == fold
            require(not set(ctx["scene"][cal]) & set(ctx["scene"][test]), "scene")
            kth = int(np.ceil((cal.sum()+1)*(1-F["fpr"])))
            line = np.sort(value[cal])[kth-1]
            flag[test] = value[test] > line
            limits.append(dict(model=model, method=method, fold=fold,
                               n=cal.sum(), order=kth, threshold=line))
        saved[method] = value
        if method == "original":
            require(np.array_equal(flag, np.load(OLD/model/"flags.npz")["original"]), "prior flags")
        for group, mask in groups.items():
            rows.append(dict(model=model, method=method, group=group, n=mask.sum(),
                             alarm=flag[mask].sum(), rate=flag[mask].mean()))
    np.savez_compressed(OUT / f"{model}_{suffix}.npz", **saved)
    return rows, limits


def run():
    data, _ = inputs()
    manifest = read(OUT / "archive.json")
    shutil.copyfile(FILE, OUT / FILE.name)
    checks, rates, limits = [], [], []
    for name in P["models"]:
        stamp = manifest["source"][name]
        bank = load_bank(name, stamp)
        path = OLD / name / "context.npz"
        require(digest(path) == stamp["context"], "context")
        ctx = dict(np.load(path))
        require(not set(ctx["scene"]) & set(bank[-1]), "bank leakage")
        audit = read(OLD/name/"audit.json")
        packs, ab = {}, {}
        for tag in ("normal", *P["conditions"], "external"):
            mask, ids, y = features(name, tag, audit, ctx, stamp)
            if tag == "normal":
                c = {k: v[mask] for k, v in ctx.items()}
                x = y
            if tag in P["conditions"]:
                ab[tag] = displacements(x, y, ids)
            packs[tag] = y
        ctrl = {t: ordinary(name, t, stamp) for t in F["ordinary"]}
        checks.extend(controls(name, data, c, ctx, x, ctrl, ab))
        order = list(dict.fromkeys(ctx["role"]))
        require(np.array_equal(ctx["role"], np.concatenate([
            np.full(len(packs[t][0]), t) for t in order])), "order")
        early, late = (np.vstack([packs[t][i] for t in order]) for i in (0, 2))
        theta, pred = ctx["az"], ctx["pred"]
        replace = pred.copy()
        sel = ctx["success"]
        replace[sel] = c["pred"][ctx["ids"][sel]]
        s = dict(original=np.load(OLD/name/"scores.npz")["original"])
        s["ratio"], s["late"] = score(bank, theta, pred, early, late)
        s["shuffle_ratio"], s["shuffle_late"] = score(bank, theta, pred, early, late, True)
        s["oracle_ratio"], s["oracle_late"] = score(bank, theta, replace, early, late)
        rows, lines = evaluate(name, ctx, s)
        rates.extend(rows)
        limits.extend(lines)
        print(name, "checked", flush=True)
    for filename, items in [("ordinary", checks), ("single", rates), ("thresholds", limits)]:
        pd.DataFrame(items).to_csv(OUT / (filename + ".csv"), encoding="utf-8", index=False)
    manifest.update(followup=digest(FILE), code_followup=digest(Path(__file__)))
    (OUT/"followup.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
