"""Verify the historical multi-location control on exactly the new panel."""
import numpy as np
import yaml

from common051 import HERE, ROOT, Q, OUT, TAGS, data, require, selection, load_result, save_table
from evaluate051 import thresholds
from diagnose051 import auc

L = yaml.safe_load((HERE/"legacy.yaml").read_text("utf-8"))
OLD = ROOT / L["source"]


def check_source():
    for name, sha in L["hashes"].items():
        data.checked(OLD/name, sha)
    meta, now = data.read(OLD/"archive.json"), data.read(OUT/"inputs.json")
    for key, old_key in (("manifest","data"), ("supplement","supplement"),
                         ("weight","weight"), ("caches","cache")):
        require(now[key] == meta[old_key], key)
    return meta


def historical():
    meta = check_source()
    start = 0
    lookup = {}
    identity = dict(np.load(OLD/"identity.npz"))
    with np.load(OLD/"scores.npz") as scores:
        old_score = scores["shuffle"]
    for tag, contract in meta["tags"].items():
        sl = slice(start, start+contract["n"])
        lookup[tag] = sl
        start += contract["n"]
    require(start == len(old_score), "identity length")
    items = {}
    for tag in Q["priority"]:
        role, idx = selection(tag)
        sl = lookup[role]
        ref = load_result(role)
        with np.load(data.checked(OLD/(role+".npz"), meta["tags"][role]["sha"])) as z:
            views = z["other"][idx, 1:1+L["reorders"]].astype(float)
            logits = z["z"][idx].astype(float)
        pred = logits.argmax(1)
        exclude = np.eye(logits.shape[1], dtype=bool)[pred]
        row = np.arange(len(pred))
        initial = logits[row, pred] - np.where(exclude, -np.inf, logits).max(1)
        changed = views[row, :, pred]-np.where(exclude[:, None], -np.inf, views).max(2)
        sequential = initial-changed.mean(1)
        np.testing.assert_allclose(sequential, old_score[sl][idx], rtol=1e-5, atol=1e-6)
        for field in ("ids", "scene", "label", "success", "fold", "pred"):
            require(np.array_equal(identity[field][sl][idx], ref[field][idx]), (tag, field))
        items[tag] = dict(shuffle=sequential, success=ref["success"][idx], ids=ref["ids"][idx])
    return items


if __name__ == "__main__":
    items = historical()
    key = "shuffle"
    n = items["normal"][key]
    t, t1 = thresholds(items["calibration"], key)
    results = []
    for tag in TAGS:
        require(np.array_equal(items[tag]["ids"], items["normal"]["ids"]), tag)
        p = items[tag][key][items[tag]["success"]]
        results.append(dict(tag=tag, n=len(n), success=len(p), auc=auc(p,n),
                            threshold=t, threshold1=t1, tpr=(p>t).mean(),
                            tpr1=(p>t1).mean(), fpr=(n>t).mean(), fpr1=(n>t1).mean()))
    frame = save_table("r043_reordering", results)
    print(frame.round(4).to_string(index=False))
    print(frame.mean(numeric_only=True))
