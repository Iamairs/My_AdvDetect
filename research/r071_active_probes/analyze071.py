"""Paired summaries and scene bootstrap. No network import, fitting, or sign selection."""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
REPORT = OUT / "results"
E = P["evaluation"]
MAIN, PEERS, REFS = (E[k] for k in ("primary", "paired", "references"))
SEEDS = P["training"]["seeds"]
DIRECT = E["conditions"]
TRANSFER = {source: [source+"__"+t for t in DIRECT[:6]] for source in E["cross_source"]}
STORAGE = ["q8__"+t for t in E["storage"]]
CONTROLS = ["normal", *E["controls"]]
GROUPS = {"direct8": DIRECT, "direct6": DIRECT[:6], "weak": DIRECT[:3], "strong": DIRECT[3:6],
          "boundary": DIRECT[-2:], **TRANSFER}
PAIRS = dict(zip(MAIN, PEERS))
EXTRA = ["proj_raw", "proj_loss", "swap_feature", "swap_diff", "cancel_after", "cancel_unconditioned",
         "cancel_quiet_raw", "interact_norm", "interact_single", "conflict_detail", "conflict_coarse",
         "invariant_shuffled", "invariant_relative", "jpeg_direction", "jpeg_limited"]
ALL = MAIN + PEERS + REFS + EXTRA


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def save(rows, filename):
    REPORT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(REPORT/(filename+".csv"), index=False, encoding="utf-8", float_format="%.12g")
    return frame


def path(seed, tag):
    return OUT / str(seed) / "observations" / (tag + ".npz")


def load(seed, group):
    file = path(seed, group)
    meta = read(file.with_suffix(".json"))
    check(meta["sha256"] == digest(file), file)
    if group in ("cal", "cal17"):
        check(meta["sha256"] == read(OUT/str(seed)/"thresholds.json")["artifacts"][group], group)
    else:
        check(meta["cutoff"] == digest(OUT/str(seed)/"thresholds.json"), file)
        check(meta["binding"]["code"] == read(OUT/"frozen.json")["code"], file)
    with np.load(file, allow_pickle=False) as arrays:
        return dict(arrays)


def available(seed, partial):
    lock = read(OUT/"frozen.json")
    check(digest(OUT/str(seed)/"thresholds.json") == lock["thresholds"][str(seed)], "lock")
    required = CONTROLS + DIRECT + sum(TRANSFER.values(), []) + STORAGE
    if seed != SEEDS[0]:
        required = E["seeds_sensitivity"]
    names = ["cal", "cal17", *required]
    if partial:
        names = [t for t in names if path(seed, t).with_suffix(".json").exists()]
    packs = {t:load(seed, t) for t in names}
    normal = packs["normal"]
    check(len(normal["ids"]) == 472 and len(set(normal["scene"])) == 93, "normal panel")
    check(set(normal["scene"]).isdisjoint(packs["cal"]["scene"]), "calibration leakage")
    for tag, p in packs.items():
        if tag in ("cal", "cal17"):
            continue
        check(set(p["scene"]).issubset(normal["scene"]), tag)
        check(len(np.unique(p["ids"])) == len(p["ids"]), "duplicates")
        check(np.array_equal(p["pred"], p["z"].argmax(1)), tag)
        if tag in CONTROLS:
            continue
        i = paired(p, normal)
        check((p["label"] != p["pred"]).all() and p["archived"].all(), "eligibility")
        check((p["label"] == normal["pred"][i]).all(), "clean-correct")
        check(np.array_equal(normal["scene"][i], p["scene"]), tag)
    return packs


def paired(p, normal):
    i = np.searchsorted(normal["ids"], p["ids"])
    check(np.array_equal(normal["ids"][i], p["ids"]), "pair index")
    check(np.array_equal(normal["label"][i], p["label"]), "pair label")
    return i


def auc(a, b):
    if not len(b) or not len(a):
        return np.nan
    n = len(a)
    return (rankdata(np.concatenate([a, b]))[:n].sum() - n*(n+1)/2)/(n*len(b))


def thresholds(seed, normal):
    lock = read(OUT / str(seed) / "thresholds.json")
    k = math.floor(len(normal["ids"])*E["fpr"])
    roc = {name: float(np.sort(normal[name])[-1-k]) for name in lock["names"]}
    return dict(fixed=lock["limits"]["cal_main"], strict=lock["limits"]["cal_strict"],
                source=lock["limits"]["cal17_main"], same_fp=roc)


def tables(seed, packs):
    """Count each group exactly once. Natural mistakes also enter the overall denominator."""
    normal = packs["normal"]
    wrong = normal["pred"] != normal["label"]
    rows = []
    for rule, limits in thresholds(seed, normal).items():
        for key, cut in limits.items():
            def add(tag, val, kind, context=None):
                hit = val > cut
                row = dict(seed=seed, method=key, rule=rule, group=tag, role=kind, threshold=cut,
                           n=len(val), k=int(hit.sum()), rate=hit.mean() if len(val) else np.nan)
                if context is not None:
                    same = normal[key][paired(context, normal)]
                    row.update(auroc=auc(val, normal[key]), auc_mistake=auc(val, normal[key][wrong]),
                               auc_correct=auc(val, normal[key][~wrong]), auc_matched=auc(val, same),
                               above_own=int((val > same).sum()), new_tp=int((hit & (same <= cut)).sum()))
                rows.append(row)
            add("mistakes", normal[key][wrong], "subset")
            add("correct", normal[key][~wrong], "subset")
            for tag, p in packs.items():
                if tag in ("cal", "cal17"):
                    role = "calibration"
                elif tag in CONTROLS:
                    role = "control"
                elif tag in DIRECT:
                    role = "direct"
                elif tag in STORAGE:
                    role = "storage"
                else:
                    role = "transfer"
                add(tag, p[key], role, None if role in ("control","calibration") else p)
                if tag == "external":
                    valid = p["pred"] == p["label"]
                    add("unseen_correct", p[key][valid], "subset")
                    add("unseen_wrong", p[key][~valid], "subset")
    return rows


def summary(details):
    out = []
    for (seed, rule, method), frame in details.groupby(["seed","rule","method"], sort=False):
        t = frame.set_index("group")
        row = dict(seed=seed, rule=rule, method=method, threshold=t.at["normal", "threshold"])
        for key in (*CONTROLS, "mistakes", "correct", "unseen_correct", "unseen_wrong"):
            if key in t.index:
                row[key] = t.at[key,"rate"]
        for key, tags in GROUPS.items():
            if set(tags).issubset(t.index):
                h = t.loc[tags]
                row.update({key:h.rate.mean(), "auc_"+key:h.auroc.mean(),
                            "matched_"+key:h.auc_matched.mean(), "vs_wrong_"+key:h.auc_mistake.mean()})
        out.append(row)
    return pd.DataFrame(out)


def comparisons(packs, limits):
    out = []
    normal = packs["normal"]
    for rule, cuts in limits.items():
        if rule not in ("fixed", "same_fp"):
            continue
        for method in MAIN:
            for baseline in (PAIRS[method], "jpeg", "regression", "md"):
                for tag, p in packs.items():
                    if tag in ("cal", "cal17"):
                        continue
                    s = p[method] > cuts[method]
                    b = p[baseline] > cuts[baseline]
                    out.append(dict(method=method, control=baseline, rule=rule, group=tag,
                                    n=len(s), both=int((s & b).sum()), only_method=int((s & ~b).sum()),
                                    only_control=int((~s & b).sum()), neither=int((~s & ~b).sum()),
                                    delta=s.mean()-b.mean()))
    return out


def transfer_same(packs, limits):
    rows = []
    for source, tags in TRANSFER.items():
        for group, key in zip(tags, DIRECT[:6]):
            if group not in packs or key not in packs:
                continue
            a, b = packs[key], packs[group]
            common, j, k = np.intersect1d(a["ids"], b["ids"], return_indices=True)
            if not len(common):
                continue
            for method in ALL:
                cut = limits[method]
                first, last = a[method][j] > cut, b[method][k] > cut
                rows.append(dict(source=source, group=key, method=method, n=len(common),
                                 n_scenes=len(set(a["scene"][j])), target=int(first.sum()),
                                 transferred=int(last.sum()), only_direct=int((first & ~last).sum()),
                                 only_transfer=int((~first & last).sum()),
                                 direct_rate=first.mean(), transfer_rate=last.mean()))
    return rows


def matched_features(packs, cuts):
    """Inspect the same successful chips under both sources without changing decisions."""
    normal = packs["normal"]
    rows = []
    for source,tags in TRANSFER.items():
        for tag, name in zip(tags,DIRECT[:6]):
            if tag not in packs:
                continue
            a, b = packs[name], packs[tag]
            ids, i, j = np.intersect1d(a["ids"],b["ids"],return_indices=True)
            k = np.searchsorted(normal["ids"],ids)
            check(np.array_equal(normal["ids"][k],ids),source)
            check(np.array_equal(a["label"][i],b["label"][j]),tag)
            if not len(i):
                continue
            for label,data,ix in (("normal",normal,k),("direct",a,i),("transfer",b,j)):
                row = dict(source=source,group=name,kind=label,n=len(i),
                           direct_larger=int((a["proj_raw"][i]>b["proj_raw"][j]).sum()))
                for m in ("proj","proj_raw","proj_spread","proj_rms","md"):
                    row[m] = np.median(data[m][ix])
                row["top_gap"] = np.median(-data["gap"][ix])
                row["alarms"] = int((data["proj"][ix]>cuts["proj"]).sum())
                rows.append(row)
    return rows


def paired_predictions(packs, cuts):
    """Post-hoc subgroups only. No detector, evaluation set or threshold changes."""
    rows = []
    limits = np.quantile(-packs["cal"]["gap"], [0.25, 0.50, 0.75])
    for source, tags in TRANSFER.items():
        for tag, key in zip(tags, DIRECT[:6]):
            a, b = packs[key], packs[tag]
            ids, i, j = np.intersect1d(a["ids"], b["ids"], return_indices=True)
            check(np.array_equal(a["scene"][i], b["scene"][j]), tag)
            same = a["pred"][i] == b["pred"][j]
            u, v = -a["gap"][i], -b["gap"][j]
            band = np.searchsorted(limits, u) == np.searchsorted(limits, v)
            for name, take in (("all", np.ones(len(ids), bool)), ("same_class", same),
                               ("same_quartile", band), ("both", same & band)):
                for method in ("proj", "md"):
                    x = a[method][i[take]] > cuts[method]
                    y = b[method][j[take]] > cuts[method]
                    rows.append(dict(source=source, group=key, method=method, subset=name,
                                     n=len(x), scenes=len(set(a["scene"][i[take]])),
                                     direct=int(x.sum()), transferred=int(y.sum()),
                                     direct_only=int((x & ~y).sum()), transfer_only=int((~x & y).sum()),
                                     direct_gap=np.median(u[take]) if len(x) else np.nan,
                                     transfer_gap=np.median(v[take]) if len(x) else np.nan,
                                     q1=limits[0], q2=limits[1], q3=limits[2]))
    return rows


def storage_checks(packs, cuts):
    rows = []
    for qname, name in zip(STORAGE, E["storage"]):
        if qname not in packs:
            continue
        raw, q = packs[name], packs[qname]
        keep = np.isin(raw["ids"], q["ids"])
        check(keep.sum() == len(q["ids"]), "quantized pairing")
        for key in ALL:
            def rate(arr):
                return (arr > cuts[key]).mean() if len(arr) else np.nan
            rows.append(dict(method=key, group=name, n=len(keep), retained=int(keep.sum()),
                             raw_all=rate(raw[key]), raw_retained=rate(raw[key][keep]),
                             rounded=rate(q[key]), raw_recovered=rate(raw[key][~keep])))
    return rows


def bootstrap(packs, thresholds):
    """Keep whole scenes together, including across attack groups. Cutoffs remain locked."""
    spec = E["uncertainty"]
    g = np.unique(packs["normal"]["scene"])
    rng = np.random.default_rng(spec["seed"])
    weights = rng.multinomial(len(g), np.full(len(g), 1/len(g)), size=spec["repeats"]).astype(float)
    methods = MAIN+PEERS+REFS+["jpeg_direction","cancel_after","invariant_shuffled","invariant_relative"]
    rows = []
    subjects = {**GROUPS, **{c:[c] for c in CONTROLS}}
    for rule in ("fixed", "same_fp"):
        cuts = thresholds[rule]
        groups = {}
        for tag, arr in packs.items():
            if tag in ("cal", "cal17"):
                continue
            idx = np.searchsorted(g, arr["scene"])
            hits = np.stack([arr[key] > cuts[key] for key in methods], axis=1)
            obs = np.zeros((len(g), len(methods)))
            np.add.at(obs, idx, hits.astype(float))
            den = weights @ np.bincount(idx, minlength=len(g))
            num = weights @ obs
            groups[tag] = hits.mean(0), np.divide(num, den[:, None], out=np.full_like(num, np.nan),
                                                  where=den[:, None] > 0)
        for subject, tags in subjects.items():
            if not set(tags).issubset(groups):
                continue
            value, simulated = [np.mean(v, axis=0) for v in zip(*(groups[tag] for tag in tags))]
            for j, m in enumerate(methods):
                for ref in (["none", PAIRS[m], "jpeg", "regression", "md"] if m in MAIN else ["none"]):
                    k = methods.index(ref) if ref != "none" else None
                    sample = simulated[:, j] if k is None else simulated[:, j]-simulated[:, k]
                    estimate = value[j] if k is None else value[j]-value[k]
                    lo, hi = np.nanpercentile(sample, [2.5, 97.5])
                    rows.append(dict(method=m, reference=ref, rule=rule, group=subject,
                                     value=estimate, lo=lo, hi=hi, valid=int(np.isfinite(sample).sum())))
    return rows


def calibration_sensitivity(packs, cutoffs):
    """Post-hoc sensitivity only: resample whole calibration scenes, keep all test rows fixed."""
    spec = E["uncertainty"]
    calibration = packs["cal"]
    groups, idx = np.unique(calibration["scene"],return_inverse=True)
    random = np.random.default_rng(spec["seed"])
    weights = random.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=spec["repeats"])
    obs = weights[:,idx]
    sizes = obs.sum(axis=1)
    subjects = {**{k:[k] for k in CONTROLS}, **GROUPS}
    rows = []
    for rule, alpha in (("fixed",E["fpr"]),("strict",E["secondary_fpr"])):
        pos = np.ceil((sizes+1)*(1-alpha)).astype(int)
        check(np.all(pos<=sizes),"too few calibration observations")
        measurements = {}
        for key in MAIN + ["md","jpeg","proj_raw"]:
            order = np.argsort(calibration[key])
            ranks = obs[:,order].cumsum(axis=1)
            j = (ranks >= pos[:,None]).argmax(axis=1)
            cut = calibration[key][order[j]]
            for i in (0, len(cut)//2, len(cut)-1):
                sample = np.repeat(calibration[key],obs[i])
                k = len(sample)-math.floor((len(sample)+1)*alpha)
                check(cut[i]==np.sort(sample)[k], ("calibration resample",rule,key))
            batch = np.r_[cutoffs[rule][key],cut]
            res = {}
            for tag,p in packs.items():
                if tag in ("cal","cal17"):
                    continue
                sorted_scores = np.sort(p[key])
                res[tag] = 1-np.searchsorted(sorted_scores,batch,side="right")/len(sorted_scores)
            for subject,tags in subjects.items():
                if set(tags).issubset(res):
                    measurements[key,subject] = np.mean([res[t] for t in tags],axis=0)
        for (method,subject), values in measurements.items():
            for ref in (("none","md","proj_raw") if method=="proj" else ("none",)):
                sample = values if ref=="none" else values-measurements[ref,subject]
                lo,med,hi = np.percentile(sample[1:],[2.5,50,97.5])
                rows.append(dict(rule=rule,method=method,reference=ref,group=subject,
                                 observed=sample[0],lo=lo,median=med,hi=hi,n=len(sample)-1))
    return rows


def diagnostics(packs, cuts):
    out = []
    for tag,p in packs.items():
        if tag in ("cal", "cal17"):
            continue
        x = p["cancel_after"]
        y = p["cancel_a"]
        z = p["cancel_quiet_raw"]
        flags = dict(rank8=(p["proj_rank"] == 1).mean(),
                     proj_rms=p["proj_rms"].mean(), proj_loss=p["proj_loss"].mean(),
                     proj_raw=np.median(p["proj_raw"]), proj_spread=np.median(p["proj_spread"]),
                     amplification=np.exp(np.median(p["swap"])),
                     swap_all=np.median(p["swap_all"]), swap_diff=np.median(p["swap_diff"]),
                     cancel_better=(x < y).mean(), cancel_less_quiet=(x < z).mean(),
                     cancelled=x.mean()/y.mean(), quiet=z.mean()/y.mean(),
                     cancel_initial=y.mean(), cancel_remaining=x.mean(), interact=p["interact"].mean(),
                     interact_energy=p["interact_raw"].mean(), interaction_singles=p["interact_single"].mean(),
                     inv_trained=p["invariant"].mean(), inv_random=p["invariant_random"].mean(),
                     inv_ratio=p["invariant"].mean()/p["invariant_random"].mean(),
                     inv_shuffled=p["invariant_shuffled"].mean(),
                     inv_rms=p["invariant_rms"].mean(), inv_relative=np.median(p["invariant_relative"]),
                     inv_better=(p["invariant"]<p["invariant_random"]).mean())
        out.append(dict(group=tag, n=len(x), **flags))
    return out


def stability(panels, steps):
    first = panels[SEEDS[0]]
    out = []
    for tag in E["seeds_sensitivity"]:
        if any(tag not in a for a in panels.values()):
            continue
        for m in MAIN+["cancel_after", "invariant_relative"]:
            hits = []
            for seed, panel in panels.items():
                check(np.array_equal(first[tag]["ids"], panel[tag]["ids"]), tag)
                hits.append(panel[tag][m] > steps[seed]["fixed"][m])
            rates = [h.mean() for h in hits]
            out.append(dict(group=tag, method=m, n=len(hits[0]), first=rates[0], second=rates[1],
                            last=rates[2], minimum=min(rates), maximum=max(rates),
                            unanimous_yes=np.logical_and.reduce(hits).sum(),
                            discrepant=int((np.any(hits, axis=0)!=np.all(hits, axis=0)).sum())))
    return out


def partial():
    packs = available(SEEDS[0], True)
    rows = tables(SEEDS[0], packs)
    result = pd.DataFrame(rows)
    out = result[(result.rule=="fixed")&result.method.isin(ALL[:17])]
    print(out.pivot(index="method", columns="group", values="k").to_string())
    print(result.groupby("group")["n"].first().to_dict())
    print(summary(result).query("rule == 'fixed'").set_index("method").loc[MAIN+PEERS+REFS].round(3).to_string())


def main():
    panels = {seed:available(seed, False) for seed in SEEDS}
    limits = {seed:thresholds(seed, packs["normal"]) for seed, packs in panels.items()}
    detail = save([r for seed, packs in panels.items() for r in tables(seed, packs)], "detail")
    summary_df = save(summary(detail), "summary")
    a = panels[SEEDS[0]]
    t = limits[SEEDS[0]]
    save(comparisons(a,t), "overlap")
    save(transfer_same(a,t["fixed"]), "source_match")
    save(matched_features(a,t["fixed"]), "matched_features")
    save(paired_predictions(a,t["fixed"]), "paired_predictions")
    save(storage_checks(a,t["fixed"]), "storage")
    save(bootstrap(a,t), "intervals")
    save(calibration_sensitivity(a,t), "cal_sensitivity")
    save(diagnostics(a,t["fixed"]), "diagnostics")
    save(stability(panels,limits), "stability")
    matrix = summary_df[(summary_df.seed == SEEDS[0]) & (summary_df.rule == "fixed")]
    print(matrix.set_index("method").loc[ALL, ["normal","external","noise_8","gaussian4","speckle","mistakes",
         "direct8","direct6","boundary", *E["cross_source"], "auc_direct8"]].round(4).to_string())
    print("counts", {k:len(v["ids"]) for k,v in a.items()})
    print("wrote", REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    if parser.parse_args().partial:
        partial()
    else:
        main()
