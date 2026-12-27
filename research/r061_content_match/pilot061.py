"""Paired analysis on the pre-existing screening fold only, including two matched controls."""
import sys
import time

import numpy as np
import pandas as pd
import torch

from base061 import (
    P, D, R, M, G, OUT, INFO, check, source, load_group, old_target, checked_model, Probe,
    archive, identity, setup, basis_matrix, hash_array, score, cut, write, digest,
)
from pairs061 import match, cells, rms, noise, win, interval


def panel(d):
    normal = d.clean("normal")
    original, _ = archive("scores/screen/normal")
    loc = original["ids"]
    check(len(loc)==D["count"]==len(set(original["scene"])), "scope")
    check(np.all(original["fold"]==D["screen"]), "screen")
    cal, binding = archive("scores/calibration/normal")
    check(len(cal["ids"])==D["n_cal"] and np.all(cal["fold"]==D["cal"])
          and not set(cal["scene"]) & set(original["scene"]), "calibration")
    cutoff = cut(cal[M["score"]],M["alpha"])
    inputs, records, links = {}, {}, {"calibration":binding["sha256"]}
    for tag in ("normal",D["primary"],*D["secondary"]):
        x, data = load_group(d,normal,tag)
        old, meta = archive("scores/screen/"+tag)
        pos = {item:i for i,item in enumerate(data["ids"])}
        ix = np.array([pos[item] for item in loc])
        for k in ("ids","scene","label","fold"):
            np.testing.assert_array_equal(old[k],original[k])
            np.testing.assert_array_equal(old[k],data[k][ix])
        inputs[tag] = np.ascontiguousarray(x[ix])
        check(hash_array(inputs[tag])==meta["images"],tag)
        records[tag] = old
        links[tag] = dict(sha256=meta["sha256"],images=meta["images"])
    x, data, binding = old_target(d, normal,D["other"])
    inputs["transfer"] = np.ascontiguousarray(x[loc])
    records["transfer"] = {k:v[loc] for k,v in data.items()}
    for k in ("ids","scene","label","fold"):
        np.testing.assert_array_equal(records["transfer"][k],original[k])
    links["transfer"] = binding
    base = inputs["normal"]
    power = rms(inputs[D["primary"]]-base)
    pairs = match(original["label"], base.mean((1,2,3), dtype=float),power,D)
    check(len(np.unique(pairs))==pairs.size and
          np.all(original["label"][pairs[:,0]]==original["label"][pairs[:,1]]),"pairing")
    rng = np.random.default_rng(D["seed"])
    for key in D["noise"]:
        inputs[key] = noise(base,power,key,rng,D)
        links[key] = dict(images=hash_array(inputs[key]),max_error=float(abs(rms(inputs[key]-base)-power).max()))
    return inputs, records, pairs, cutoff, links


def score_aligned(probe, basis, base, pairs, z, pace):
    # Match the archived batch size and position even for the last partial batch.
    # Unpaired images are padding and never contribute to the four-cell comparison.
    halves = []
    for start in (0, 2):
        batch = base.copy()
        batch[pairs] = z[:, start:start+2]
        halves.append(score(probe, basis, batch, pace))
    return {k: np.concatenate([part[k][pairs] for part in halves], axis=1)
            for k in halves[0]}


def describe(fields, draws, cutoff):
    s = fields["share"]
    v = win(s)
    lo, hi = interval(v,draws,M["level"])
    rel = (s[:,:2].sum(1)/s[:,2:].sum(1))
    res = dict(pairs=len(s), wins=int((v==1).sum()), ties=int((v==.5).sum()),
               win_rate=v.mean(), lower=lo, upper=hi, median_ratio=np.median(rel),
               geo_ratio=np.exp(np.log(rel).mean()), energy=np.nanmedian(fields["energy"]),
               retained_pixels=fields["inside"].mean(),
               matched_hits=int((s[:,:2]>cutoff).sum()), exchanged_hits=int((s[:,2:]>cutoff).sum()),
               swapped_rms_ratio=np.median(fields["rms"][:,2:].sum(1)/
                                    np.maximum(fields["rms"][:,:2].sum(1),D["rms_floor"])),
               margin_win=win(fields["gap"]).mean(),
               matched_wrong=int((fields["pred"][:,:2]!=fields["label"]).sum()),
               exchanged_wrong=int((fields["pred"][:,2:]!=fields["label"]).sum()))
    return res


def go():
    t0 = time.monotonic()
    setup()
    d = source()
    inputs, refs, pairs, cutoff, links = panel(d)
    basis = basis_matrix()
    probe, pace = Probe(checked_model()), d.Pace()
    base = inputs["normal"]
    base_ref = refs["normal"]
    arr = {k: base_ref[k][pairs] for k in ("ids","scene","label")}
    print("screen", len(base), "pairs",len(pairs),"threshold",cutoff,flush=True)
    report, raw, agreement = [], {}, {}
    for name in ("normal",D["primary"]):
        s = score(probe,basis,inputs[name],pace)
        expected = refs[name][M["score"]]
        np.testing.assert_allclose(s["share"],expected,rtol=R["projection_rtol"],atol=0)
        np.testing.assert_array_equal(s["pred"],refs[name]["pred"])
        j = np.random.default_rng(M["reference_seed"]).permutation(len(base))[:M["reference_n"]]
        agreement[name] = dict(max_relative_error=float(abs(s["share"]/expected-1).max()),
                               reference_alerts=int((s["share"][j]>cutoff).sum()))
        print("verified", name, agreement[name],flush=True)
    rng = np.random.default_rng(M["seed"])
    draws = rng.integers(len(pairs),size=(M["repeats"],len(pairs)))
    for tag in [D["primary"],*D["noise"],"transfer",*D["secondary"]]:
        y = inputs[tag]
        for strict in (False, True):
            view = "interior" if strict else "full"
            z, meta = cells(base, y, pairs, strict)
            rec = score_aligned(probe,basis,base,pairs,z,pace)
            if tag in refs and tag!="transfer" and not strict:
                np.testing.assert_allclose(rec["share"][:,:2],refs[tag][M["score"]][pairs],
                                           rtol=R["projection_rtol"],atol=0)
            fields = {**rec,**meta,**arr}
            if tag in refs:
                fields["source_success"] = refs[tag]["success"][pairs]
            row = dict(tag=tag,view=view,**describe(fields,draws,cutoff))
            report.append(row)
            raw[tag,view] = rec["share"]
            print(tag,view,"wins",row["wins"],"ratio",round(row["median_ratio"],3),
                  "hits",row["matched_hits"],row["exchanged_hits"],
                  "energy",round(row["energy"],3),"peak",pace.maximum,flush=True)
            path = OUT/"screen"/(tag+"_"+view+".npz")
            d.store_pack(path,fields,dict(tag=tag,view=view,inputs=hash_array(z),
                         sources=identity("pilot061.py"),basis=P["basis"],threshold=cutoff))
            pd.DataFrame(report).to_csv(OUT/"screen.csv",index=False,encoding="utf-8")
    rows = {(r["tag"],r["view"]):r for r in report}
    main = rows[D["primary"],"interior"]
    delta = {}
    for t in [*D["noise"],"transfer"]:
        dv = win(raw[D["primary"],"interior"])-win(raw[t,"interior"])
        delta[t] = [float(dv.mean()),*interval(dv,draws,M["level"])]
    passed = (min(rows[D["primary"],v]["lower"] for v in ("full","interior"))>G["win_lower"]
              and min(delta[t][0] for t in D["noise"])>=G["min_win_gap"]
              and main["energy"]>=G["min_median_energy"])
    stats = dict(base=P["base"], model=P["model"], dataset=INFO["data"], digest=INFO["digest"],
                 weight=P["weight"],basis=P["basis"],sources=identity("pilot061.py","test061.py"),
                 inputs=links, calibration=cutoff, agreement=agreement,
                 primary_clear=bool(passed), paired_gap=delta,
                 transfer_clear=bool(rows["transfer","interior"]["win_rate"]>=G["min_transfer_win"]),
                 temperature=pace.maximum,elapsed=time.monotonic()-t0, pairs=pairs.tolist(),
                 gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__,
                 python=sys.version, scores=digest(OUT/"screen.csv"))
    write(OUT/"pilot.json",stats)
    print("gate",stats["primary_clear"],stats["transfer_clear"],delta,flush=True)


if __name__ == "__main__":
    go()
