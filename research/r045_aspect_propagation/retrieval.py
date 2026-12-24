"""Check what changes if the reference lookup has no access to predicted class."""
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from measure import OUT, OLD, HERE, ROOT, P, require, read, digest
from followup import load_bank, evaluate

FILE = HERE / "retrieval.yaml"
R = yaml.safe_load(FILE.read_text(encoding="utf-8"))


def lookup(descriptor, reference, theta, angle, bound):
    sets = []
    for start in range(0, len(theta), R["chunk"]):
        j = slice(start, start + R["chunk"])
        sim = descriptor[j].astype(float) @ reference.T
        if bound:
            diff = np.abs((theta[j, None]-angle+180) % 360 - 180)
            sim[diff.round(6) > R["angle_deg"]] = -np.inf
        best = np.argsort(-sim, axis=1, kind="stable")[:, :R["neighbors"]]
        require(np.isfinite(np.take_along_axis(sim, best, axis=1)).all(), "coverage")
        sets.append(best)
    return np.vstack(sets)


def process(model, stamp):
    spec = ROOT / R["prior"]
    prev = yaml.safe_load(spec.read_text(encoding="utf-8"))
    source = ROOT / prev["output"]
    bank = load_bank(model, stamp)
    path = OLD / model / "context.npz"
    require(digest(path) == stamp["context"], "context")
    ctx = dict(np.load(path))
    names = list(dict.fromkeys(ctx["role"]))
    prev_n = ctx["role"] != "external"
    require(names == [*prev["roles"], "external"], "sequence")

    def layout(key):
        f = source / f"{model}_{key}.npz"
        meta = read(f.with_suffix(".json"))
        require(digest(f) == meta["sha256"] and meta["checkpoint"] == stamp["checkpoint"], f)
        if key == "views":
            require(meta["protocol"] == digest(spec), spec)
        stamp[key] = meta["sha256"]
        return np.load(f)

    with layout("views") as v, layout("external_features") as ext:
        require(np.array_equal(v["ids"], ctx["ids"][prev_n]), "query order")
        require(np.array_equal(ext["logits"].argmax(1), ctx["pred"][~prev_n]), "serial order")
        require(np.array_equal(ctx["role"][prev_n], ctx["role"][:prev_n.sum()]), "roles")
        query = np.vstack((v["shape"][-prev_n.sum():], ext["layout"]))
        ref = v["ref"].astype(float)
    require(len(ref) == len(bank[0]) and len(query) == len(prev_n), "size")
    feats = []
    for tag in names:
        f = OLD/"observations"/model/(tag+".npz")
        require(digest(f) == stamp["files"][tag], tag)
        with np.load(f) as pack:
            feats.append([pack[k] for k in ("early", "late", "logits")])
    early, late, logits = [np.vstack(col).astype(float) for col in zip(*feats)]
    probs = softmax(logits, axis=1)
    scores, summary, ids = {}, [], {}
    for prefix in ["angle", "free"]:
        idx = lookup(query, ref, ctx["az"], bank[0], prefix == "angle")
        ids[prefix] = idx
        shallow = np.sqrt(np.mean((early[:, None] - bank[2][idx])**2, axis=2))
        deep = np.sqrt(np.mean((late[:, None] - bank[3][idx])**2, axis=2))
        require(shallow.min() > 0, prefix)
        scores[prefix+"_late"] = np.median(deep, axis=1)
        scores[prefix+"_ratio"] = np.median(deep/shallow, axis=1)
        cls = bank[1][idx[:, 0]]
        scores[prefix+"_class"] = 1 - probs[np.arange(len(idx)), cls]
        # This diagnostic compares predictions with labels only after retrieval.
        for tag in names:
            sel = ctx["role"] == tag
            if tag in P["conditions"]:
                sel &= ctx["success"]
            summary.append(dict(model=model, method=prefix, group=tag, n=sel.sum(),
                                correct=(cls[sel] == ctx["label"][sel]).mean()))
    np.savez_compressed(OUT / f"{model}_retrieval_ids.npz", **ids)
    rows, lines = evaluate(model, ctx, scores, "retrieval")
    return rows, lines, summary


def run():
    meta = read(OUT / "followup.json")
    shutil.copyfile(FILE, OUT / FILE.name)
    stats = [[], [], []]
    for model in P["models"]:
        for items, data in zip(stats, process(model, meta["source"][model])):
            items.extend(data)
    for name, data in zip(["retrieval", "retrieval_thresholds", "support"], stats):
        pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8")
    meta.update(retrieval=digest(FILE), code_retrieval=digest(Path(__file__)))
    (OUT/"retrieval.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
