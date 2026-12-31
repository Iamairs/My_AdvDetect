"""Evaluate the locked group detector on the previously verified direct-attack fold."""
import csv
import math

from common80 import (P, ROOT, OUT, inventory, load, validate, read, digest, write, score,
                      signature, check, calibrate, np)


def locked():
    lock = read(OUT / "lock.json")
    check(signature() == lock["code"], "training sources changed")
    for name, sha in lock["files"].items():
        check(digest(OUT / name) == sha, name)
    with np.load(OUT / "frozen.npz", allow_pickle=False) as data:
        params = dict(data)
    check(params["names"].tolist() == lock["methods"], "frozen order")
    with np.load(OUT / "clean.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(params["threshold"], calibrate(data["calibration"]))
    return params


def metrics(normal, adv, cut):
    neg = np.sort(normal)
    left, right = [np.searchsorted(neg, adv, side=s) for s in ("left", "right")]
    auc = (left + right).mean() / (2 * len(neg))
    budget = math.floor(len(neg) * P["alpha"])
    scan = neg[-budget-1]
    hits = int((adv > scan).sum())
    fixed = int((adv > cut).sum())
    return dict(auroc=auc, tpr5=hits / len(adv), fp5=int((neg > scan).sum()), tp5=hits,
                scan_cut=scan, fixed_tpr=fixed / len(adv), fixed_tp=fixed)


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reduce_rows(rows, names, tags):
    reduced = []
    fields = ["auroc", "tpr5", "fixed_fpr", "fixed_tpr", "natural_fpr", "external_fpr"]
    for method in dict.fromkeys(name.split("_")[0] if name[-4:].isdigit() else name
                                for name in names):
        sub = [row for row in rows if row["name"] == method or
               row["name"] in [f"{method}_{s}" for s in P["seeds"]]]
        for tag in [*tags, "macro"]:
            r = [v for v in sub if tag == "macro" or v["attack"] == tag]
            avg = {f: float(np.mean([v[f] for v in r])) for f in fields}
            n = sum(v["n"] for v in r if v["name"] == sub[0]["name"])
            reduced.append(dict(method=method, attack=tag, n=n, **avg))
            if method == "learned" or tag == "macro":
                print(f"{method:16} {tag:18} {n:5}", " ".join(f"{100*v:6.2f}" for v in avg.values()))
    return reduced


def main():
    inv, params = inventory(), locked()
    ref = ROOT / P["reference"]
    check(digest(ref) == P["reference_sha"], "r076 index")
    names = params["names"].tolist()
    cuts = params["threshold"]
    saved, audit = {"names": names, "cuts": cuts}, {}
    clean_scenes = set().union(*(load(k, inv)["scene"] for k in ("fit", "dev", "cal17")))
    counts = dict(zip(P["direct"], P["valid_counts"]))
    base = load("normal", inv, evaluation=True)
    np.testing.assert_array_equal(base["ids"], np.arange(len(base["label"])))
    with np.load(ref, allow_pickle=False) as refdata:
        for tag in ["normal", "external", *P["direct"]]:
            pack = base if tag == "normal" else load(tag, inv, evaluation=True)
            mask = pack["fold"] == P["fold"]
            if tag in counts:
                mask &= pack["success"]
                mask &= np.isin(pack["ids"], refdata[tag + "_ids"])
            x = {k: v[mask] for k, v in pack.items()}
            ids = x["ids"]
            check(len(ids) == len(set(ids)), "duplicate index " + tag)
            check(len(ids) == (counts[tag] if tag in counts else P["counts"][tag]), tag)
            check(not set(x["scene"]).intersection(clean_scenes), "normal split overlap")
            if tag != "external":
                for key in ("ids", "pred"):
                    np.testing.assert_array_equal(x[key], refdata[tag + "_" + key])
                for key in ("scene", "label", "fold"):
                    np.testing.assert_array_equal(x[key], base[key][ids])
            if tag in counts:
                check(np.all(base["label"][ids] == base["pred"][ids]), "wrong original")
                check(np.all(x["pred"] != x["label"]), "failed attack in " + tag)
            audit[tag] = dict(n=len(ids), max_error=validate(x, params), scenes=len(set(x["scene"])))
            order, vals = score(x, params)
            check(order == names, "method order")
            saved[tag] = vals
            for key in ("ids", "pred", "label", "scene"):
                saved[tag + "_" + key] = x[key]
    wrong = saved["normal_pred"] != saved["normal_label"]
    check(wrong.sum() == P["counts"]["wrong"], "natural mistakes")
    rows = []
    for m, name in enumerate(names):
        normal = saved["normal"][:, m]
        false_alarm = normal > cuts[m]
        external = saved["external"][:, m] > cuts[m]
        fields = dict(fixed_cut=cuts[m], fixed_fpr=false_alarm.mean(), fixed_fp=false_alarm.sum(),
                      natural_fpr=false_alarm[wrong].mean(), external_fpr=external.mean())
        for tag in P["direct"]:
            pos = saved[tag][:, m]
            rows.append(dict(name=name, attack=tag, n=len(pos), **metrics(normal, pos, cuts[m]), **fields))
    print("Method, attack, count, AUROC, TPR@5%, fixed FPR, fixed TPR, natural FPR, external FPR")
    summary = reduce_rows(rows, names, P["direct"])
    np.savez_compressed(OUT / "scores.npz", **saved)
    save_csv("direct.csv", rows)
    save_csv("summary.csv", summary)
    write(OUT / "evaluation.json", dict(data=audit, lock=digest(OUT / "lock.json"),
          evaluator=digest(OUT.parents[1] / "research/r080_channel_groups/eval80.py"),
          scores=digest(OUT / "scores.npz")))


if __name__ == "__main__":
    main()
