"""Check existing cross-model samples and 8-bit image storage with the fixed direct cutoffs."""
import time

import numpy as np
import pandas as pd

from data058 import (
    OUT, S, TAGS, P, source, checked_model, check, digest, hash_array, read, write, signature, load_group,
)
from views058 import second, extract, V
from report058 import CHECKS, REPORT, Models, unpack
from metrics058 import table
from transfer055 import pair
from validate055 import fpath, read_result

BASE, AUX = P["model"], V["auxiliary"]
KEYS = ["ids", "scene", "fold", "label"]


def verify(a, b):
    for k in KEYS:
        check(np.array_equal(a[k], b[k]), k)


def inputs(d, normal, name, tag):
    if name=="quantized":
        images, meta = load_group(d, normal, tag)
        raw = "q8_"+tag
        old = read_result(BASE, raw)
        archive = fpath(BASE, raw)
    else:
        images = d.cached(name, tag, normal)
        meta = d.subset(name, tag)
        old = pair(name, tag)
        archive = fpath(name, tag)
    select = meta["fold"] == S["test"]
    verify({k: meta[k][select] for k in KEYS}, old)
    x = np.array(images[select])
    if name=="quantized":
        x = np.rint(x*255)/255
    check(hash_array(x) == read(archive.with_suffix(".json"))["images"], archive)
    return x, old, digest(archive.with_suffix(".json"))


def measure(d, net, aux, model, normal, correct, name, tag, cuts, pace):
    x, old, sha = inputs(d, normal, name, tag)
    present = extract(net, aux, x, pace)
    for col, ref in [("z", BASE), ("aux", AUX)]:
        check(np.array_equal(present[col], old[ref]), (name, tag, col))
    obs = dict(z=present["z"], aux=present["aux"], pool=present["context"].mean(1),
               deep=present["teacher"].mean(1))
    scores, info = model.score(obs, full=False)
    a, base, _ = unpack(tag)
    if name=="quantized":
        verify(old, a)
        valid = a["success"] & (info["primary"] != old["label"])
    else:
        valid = old["success"] & correct[old["ids"]] & (info["primary"] != old["label"])
    same = valid & (info["primary"]==info["auxiliary"])
    arrays = {**{k: old[k] for k in KEYS}, **obs, "valid": valid, "same": same,
              "source_success": old["success"], **{"score_"+k:scores[k] for k in CHECKS["sources"]}}
    d.store_pack(OUT/"shift"/name/(tag+".npz"), arrays,
                 dict(archive=sha, name=name, tag=tag, pixels=hash_array(x), thresholds=digest(REPORT/"thresholds.json"),
                      code=signature("transfer058.py"), training=digest(REPORT/"metadata.json")))
    results = []
    for key in CHECKS["sources"]:
        hits = scores[key] > cuts[key]
        results.append(dict(source=name, tag=tag, method=key, n=int(valid.sum()), tp=int(hits[valid].sum()),
                            tpr=hits[valid].mean() if valid.any() else np.nan, same=int(same.sum()),
                            same_tp=int(hits[same].sum()),
                            before=int((base[key][valid]>cuts[key]).sum()) if name=="quantized" else np.nan))
    return results


def main():
    d, net, aux = source(), checked_model(), second()
    model, pace = Models(), d.Pace()
    normal = d.clean("normal")
    old = read_result(BASE, "normal")
    verify(old, unpack("normal")[0])
    correct = np.zeros(len(normal), bool)
    correct[old["ids"]] = old["label"]==old["pred"]
    cuts = read(REPORT/"thresholds.json")
    rows = []
    for name in ["quantized", *CHECKS["transfer"]]:
        for tag in (CHECKS["quantized"] if name=="quantized" else TAGS[:6]):
            start = time.perf_counter()
            out = measure(d, net, aux, model, normal, correct, name, tag, cuts, pace)
            print(name, tag, out[0]["tp"], "/", out[0]["n"], "peak", pace.maximum,
                  round(time.perf_counter()-start, 1), "s", flush=True)
            rows.extend(out)
    df = pd.DataFrame(rows)
    table(df, "shift_detail")
    brief = df[df.source!="quantized"].groupby(["source","method"], as_index=False).agg(
        n=("n","sum"), tp=("tp","sum"), tpr=("tpr","mean"), same=("same","sum"), same_tp=("same_tp","sum"))
    table(brief, "transfer")
    print(brief[brief.method.isin(["forecast","direct","compact","margin_corrected","logits","pid"])]
          .round(4).to_string(index=False))
    print(df[(df.source=="quantized") & df.method.isin(["forecast","direct","compact","margin_corrected"])]
          .round(4).to_string(index=False))
    write(REPORT/"transfer.json", dict(sha256=digest(REPORT/"shift_detail.csv"),
                                     peak=pace.maximum, code=digest(__file__)))


if __name__ == "__main__":
    main()
