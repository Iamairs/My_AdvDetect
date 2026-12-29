"""Re-evaluate stored decisions, matches, calibration ranks and scores independently."""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import analyze071 as a
from base071 import (T, E, P, DEV, HERE, OUT, check, read, write, digest, setup,
                     checked_model, hash_array, paced)
from score071 import CFG
from stages071 import prepared, input_for, load_result, ensure_frozen
from advdetect.detectors.proposed.jad import JADDetector


def labels_and_cutoffs(panels):
    ticks = []
    for seed, packs in panels.items():
        meta = read(OUT / str(seed) / "thresholds.json")
        for tag in ("cal", "cal17"):
            pt = packs[tag]
            for label, alpha in (("main", E["fpr"]), ("strict", E["secondary_fpr"])):
                k = len(pt["ids"]) - int(np.floor((len(pt["ids"])+1)*alpha))
                for m in meta["names"]:
                    val = np.partition(pt[m], k)[k]
                    check(val == meta["limits"][f"{tag}_{label}"][m], (m, tag, k, val))
                    ticks.append((seed, tag, label, m, int((pt[m] > val).sum())))
        for k, p in packs.items():
            check(np.all(p["pred"] == p["z"].argmax(1)), k)
            check(np.allclose(p["gap"], -np.diff(np.sort(p["z"])[:,-2:]).ravel(), atol=1e-5), k)
            if seed != a.SEEDS[0]:
                other = panels[a.SEEDS[0]][k]
                for key in ("scene", "ids", "label", "pred", *a.REFS, "swap", "swap_all", "cancel_a",
                            "interact_raw", "conflict_fixed", "invariant_random", "proj_uniform"):
                    check(np.array_equal(p[key], other[key]), ("different stable control", k, key))
    return len(ticks)


def numerical_detail(panels):
    frame = pd.read_csv(a.REPORT / "detail.csv", float_precision="round_trip")
    counts = 0
    auc_count = 0
    for (seed, tag, rule), parts in frame.groupby(["seed", "group", "rule"]):
        packs = panels[seed]
        if tag in ("mistakes", "correct", "unseen_correct", "unseen_wrong"):
            source = packs["external" if tag.startswith("unseen") else "normal"]
            match = source["pred"] == source["label"]
            keep = match if "correct" in tag else ~match
        else:
            source = packs[tag]
            keep = np.ones(len(source["ids"]), bool)
        known = read(OUT/str(seed)/"thresholds.json")["limits"]
        for k in parts.itertuples():
            v = source[k.method][keep]
            clean = packs["normal"][k.method]
            if rule == "same_fp":
                thresh = np.sort(clean)[::-1][int(E["fpr"] * len(clean))]
            else:
                ref = dict(source="cal17_main", fixed="cal_main", strict="cal_strict")[rule]
                thresh = known[ref][k.method]
            check(np.isclose(k.threshold, thresh, rtol=1e-10, atol=1e-11), k.method)
            check(len(v) == k.n and np.count_nonzero(v > thresh) == k.k, (tag, k))
            if k.n:
                check(abs(k.rate - k.k/k.n) < 1e-10, "rate")
            counts += 1
            if rule == "fixed" and k.role in ("direct", "transfer", "storage"):
                truth = np.r_[np.ones(len(v)), np.zeros(len(clean))]
                diff = roc_auc_score(truth, np.r_[v, clean])-k.auroc
                check(abs(diff)<1e-10, "AUROC")
                auc_count += 1
    return dict(checked_counts=counts, checked_auc=auc_count)


def outcome_summary(panels):
    details = pd.read_csv(a.REPORT / "detail.csv")
    wide = pd.read_csv(a.REPORT / "summary.csv")
    shift = pd.read_csv(a.REPORT / "source_match.csv")
    storage = pd.read_csv(a.REPORT / "storage.csv")
    boot = pd.read_csv(a.REPORT / "intervals.csv")
    stable = pd.read_csv(a.REPORT / "stability.csv")
    first = a.SEEDS[0]
    frame = wide[wide.seed == first].set_index(["method","rule"])
    stats = {}
    for rule in ("fixed","strict","source","same_fp"):
        for method in a.ALL:
            tmp = details[(details.seed==first) & (details.method==method) & (details.rule==rule)]
            for name, tags in a.GROUPS.items():
                tp = tmp[tmp.group.isin(tags)]
                check(len(tp)==len(tags), (name, rule))
                value = np.mean(tp.k / tp.n)
                check(abs(frame.loc[(method,rule), name]-value)<1e-10, name)
            if rule == "same_fp":
                check(frame.loc[(method,rule), "normal"]<=E["fpr"], method)
    fixed = read(OUT / str(first) / "thresholds.json")["limits"]["cal_main"]
    records = panels[first]
    for entry in shift.itertuples():
        q = entry.method
        left, right = records[entry.group], records[entry.source+"__"+entry.group]
        data = pd.Series(left[q], index=left["ids"]).to_frame("a").join(
            pd.Series(right[q], index=right["ids"]).rename("b"), how="inner")
        check(len(data)==entry.n and (data.a > fixed[q]).sum()==entry.target and
              (data.b > fixed[q]).sum()==entry.transferred, "common pairs")
    for entry in storage.itertuples():
        raw, pix = records[entry.group], records["q8__"+entry.group]
        index = {v:i for i,v in enumerate(raw["ids"])}
        seen = np.array([index[v] for v in pix["ids"]])
        v = (raw[entry.method][seen] > fixed[entry.method]).mean()
        check(abs(v-entry.raw_retained)<1e-10 and entry.retained==len(seen), entry)
    for k in boot.itertuples():
        lab = (k.method, k.rule)
        val = frame.loc[lab, k.group]
        if k.reference != "none":
            val -= frame.loc[(k.reference, k.rule), k.group]
        check(abs(k.value-val)<1e-10 and k.lo<=k.hi, k)
    for row in stable.itertuples():
        checks = []
        for i in a.SEEDS:
            cut = read(OUT/str(i)/"thresholds.json")["limits"]["cal_main"][row.method]
            checks.append((panels[i][row.group][row.method] > cut).mean())
        np.testing.assert_allclose(checks, [row.first, row.second, row.last])
    stats.update(summaries=len(wide), paired=len(shift), storage=len(storage),
                 intervals=len(boot), sensitivity=len(stable))
    return stats


def verify():
    panels = {seed:a.available(seed,False) for seed in T["seeds"]}
    for seed in T["seeds"]:
        ensure_frozen(seed, evaluation=True)
    result = dict(thresholds=labels_and_cutoffs(panels), **numerical_detail(panels), **outcome_summary(panels))
    result["reports"] = {f.name:digest(f) for f in a.REPORT.glob("*.csv")}
    result["sign"] = {n:digest(HERE/n) for n in ("audit071.py","analyze071.py")}
    print({k:v for k,v in result.items() if not isinstance(v,dict)})
    write(a.REPORT / "numeric_check.json", result)


@torch.no_grad()
def replay():
    from base057 import source
    seed = T["seeds"][0]
    ensure_frozen(seed, evaluation=True)
    d = source()
    net = checked_model()
    det = prepared(net, seed)
    n = d.clean("normal")
    pace = d.Pace()
    test = CFG["validation"]
    rows = []
    jad = JADDetector(net, dict(jpeg_quality=P["baseline"]["quality"], first_layer="backbone.conv1",
                                last_layer="backbone.layer4"), DEV)
    for tag in ["normal","external","noise_8", *a.DIRECT, "vgg19__pgd_4_255","vit_tiny_patch16__pgd_4_255",*a.STORAGE]:
        original_row = load_result(seed, tag)
        x, meta, _ = input_for(d, n, tag)
        ix = np.isin(meta["ids"], original_row["ids"])
        target = a.path(seed, tag).with_suffix(".json")
        check(hash_array(x[ix]) == read(target)["pixels"], tag)
        count = min(len(original_row["ids"]), test["check_cases"])
        j = np.linspace(0,len(original_row["ids"])-1,count).astype(int)
        u = torch.from_numpy(x[ix][j]).to(DEV)
        with paced(pace):
            z, scores = det.measure(u, pace=pace)
            direct = jad.score(u)
        torch.testing.assert_close(scores["jad"], direct, rtol=0.0001, atol=1e-5)
        v = z.cpu().numpy()
        check(np.array_equal(v.argmax(1),original_row["pred"][j]),tag)
        dmax = {}
        for name, arr in scores.items():
            expected = original_row[name][j]
            value = arr.cpu().numpy()
            dmax[name] = float(np.max(abs(value-expected)/(1+abs(expected))))
            np.testing.assert_allclose(value, expected, atol=test["tolerance"],
                                       rtol=test["relative"], err_msg=(tag, name).__str__())
        best = max(dmax,key=dmax.get)
        rows.append(dict(group=tag, n=count, max_rel=dmax[best], column=best,
                         max_logit=float(abs(v-original_row["z"][j]).max())))
        print(tag,count,best,dmax[best],flush=True)
    write(a.REPORT/"replayed.json",dict(rows=rows, checks=sum(e["n"] for e in rows),
          verified_at=datetime.now().isoformat(timespec="seconds"), peak=pace.maximum))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    setup()
    if args.replay:
        replay()
    else:
        verify()
