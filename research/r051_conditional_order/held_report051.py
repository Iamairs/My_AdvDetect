"""Score the held scenes without refitting any model, threshold or decision rule."""
import argparse
import subprocess

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from common051 import (HERE, ROOT, P, Q, E, OUT, TAGS, data, require, setup, load_result, hashes,
                       selection, save_table)
from held051 import H, HELD, ROLES, K, held_indices, path, sample, load_response
from scores051 import score_batch, read_scores, score_file
from order051 import FILE, predict, trained
from split051 import evidence, strongest
from source051 import majority_bound
from evaluate051 import thresholds, summarize, intervals
from audit051 import verify_frame

PREFIX = "held/results"
METHODS = H["methods"]


def score_path(t):
    return HELD/"scores"/(t+".npz")


def identity(t):
    return dict(tag=t, fold=P["held_fold"], raw=data.digest(path(t)), model=data.digest(FILE),
                source=hashes("held.yaml","held051.py","held_report051.py","order051.py",
                              "scores051.py","capture051.py","split051.py"))


def score(t, ix, normal, model):
    x = sample(t, normal, ix)
    rec = load_response(t, ix, x)
    d, z = rec["delta"], rec["z"]
    h, diff = predict(model, x, rec["coords"])
    perm = np.random.default_rng(Q["shuffle_seed"]).permutation(K)
    a = score_batch(z, d, h, diff, Q["min_logit_diff"], perm)
    good = diff != 0
    a["black"] = (x==0).sum(axis=(1,2,3))
    for name, w in (("corrected",good*expit(-np.sign(diff)*h.astype(float))), ("raw",good*.5)):
        f, g, best = strongest(evidence(d, w, slice(None)))
        np.testing.assert_allclose(best, a[name+"_max"], rtol=1e-6, atol=1e-6)
        a[name+"_favored"], a[name+"_opposed"] = f, g
        u, v, _ = strongest(evidence(d,w,slice(0,K//2)))
        p, q, _ = strongest(evidence(d,w,slice(K//2, K)))
        a[name+"_repeated"] = (u==p)&(v==q)
    # Labels and the historical decisions are attached only after scoring.
    ref = load_result(t)
    for key in ("ids","label","scene","fold","success","a_pos_pred","b_raw_pred","pred"):
        a["historical_pred" if key=="pred" else key] = ref[key][ix]
    if t == "external":
        a["serial"] = ref["serial"][ix]
    require(all(np.isfinite(a[k]).all() for k in METHODS), t)
    data.store_pack(score_path(t), a, identity(t))
    print("scored", t, len(ix), "predictions changed", (a["pred"]!=a["historical_pred"]).sum(), flush=True)


def read(t):
    return data.read_pack(score_path(t), identity(t))


def directions(items):
    for t in TAGS:
        a = items[t]
        keep = a["success"] & (a["pred"] != a["label"])
        second = a["runner"] == a["label"]
        pairs = np.column_stack([a["pred"], a["runner"]])
        for name in ("corrected","raw"):
            match = a[name+"_opposed"] == a["label"]
            both = match & (a[name+"_favored"] == a["pred"])
            yield dict(tag=t, method=name, historical=a["success"].sum(), n=keep.sum(),
                       second=(keep&second).sum(), source=(keep&match).sum(), both=(keep&both).sum(),
                       outside_n=(keep&~second).sum(), outside_hit=(keep&~second&match).sum(),
                       same_pair=(keep & a[name+"_repeated"]).sum(),
                       top2_lookup_bound=majority_bound(pairs[keep], a["label"][keep]))


def external_rows(a, cal, fold):
    names = np.array(data.manifest()["class_names"])
    for key in METHODS:
        threshold = thresholds(cal, key)[0]
        alarm, wrong = a[key] > threshold, a["pred"] != a["label"]
        for label in np.unique(a["label"]):
            subset = a["label"] == label
            for serial in ["all", *np.unique(a["serial"][subset])]:
                use = subset if serial=="all" else subset & (a["serial"]==serial)
                yield dict(fold=fold, method=key, label=names[label], serial=serial, n=use.sum(),
                           alarms=(use&alarm).sum(), wrong=(use&wrong).sum(),
                           wrong_alarm=(use&wrong&alarm).sum(), correct=(use&~wrong).sum(),
                           correct_alarm=(use&~wrong&alarm).sum())


def report():
    items = {t:read(t) for t in ROLES}
    cal = items["calibration"] = read_scores("calibration",K)
    screen = read_scores("normal",K)
    ix = held_indices()
    for t in ROLES:
        a = items[t]
        require(not set(a["scene"]) & (set(cal["scene"]) | set(screen["scene"])), "scene split")
        ref = load_result(t)
        for key in ("ids","label","scene","fold","success"):
            require(np.array_equal(a[key],ref[key][ix[t]]), (t,key))
        require(np.all(a["fold"] == P["held_fold"]) and len(set(a["scene"]))==len(ix[t]), t)
    _, summary = summarize(items, METHODS, PREFIX, fold=P["held_fold"])
    original = pd.read_csv(OUT/"screen_1024_summary.csv", encoding="utf-8").set_index("method")
    cols = ["threshold","threshold1"]
    np.testing.assert_allclose(summary.loc[METHODS,cols], original.loc[METHODS,cols], rtol=1e-12)
    intervals(items, METHODS, PREFIX)
    labels = save_table("held/directions", list(directions(items)))
    e0 = read_scores("external",K)
    e0["serial"] = load_result("external")["serial"][selection("external")[1]]
    detail = save_table("held/external", list(external_rows(e0,cal,P["screen_fold"]))+
                        list(external_rows(items["external"],cal,P["held_fold"])))
    require(H["external_class"] in detail.label.unique(), "missing external class")
    print(detail[(detail.serial=="all") & detail.method.isin([E["primary"],H["contrast"]])].to_string(index=False))
    print(labels[labels.method=="corrected"].to_string(index=False))
    nrows = verify_frame(items, PREFIX)
    generated = {k.name:data.digest(k) for k in HELD.glob("*.csv")}
    responses = {t:data.read(path(t).with_suffix(".json")) for t in ROLES}
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,encoding="utf-8").strip()
    data.write(HELD/"verification.json", dict(base=P["base"],checked_from=revision,
               sources={k.name:data.digest(k) for k in HERE.iterdir() if k.suffix in (".py",".yaml")},
               inputs=data.digest(OUT/"inputs.json"), order=data.digest(FILE),
               calibration=data.digest(score_file("calibration",K)), responses=responses,
               scores={t:data.digest(score_path(t)) for t in ROLES}, tables=generated, rows=nrows,
               swaps=K*sum(len(ix[t]) for t in ROLES)))
    print("independently verified", nrows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags",nargs="*")
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    setup()
    require(set(args.tags) <= set(ROLES), "unknown input")
    with threadpool_limits(2):
        if args.report:
            report()
        else:
            normal, model, ix = data.clean("normal"), trained(), held_indices()
            for t in args.tags or ROLES:
                score(t, ix[t], normal, model)
