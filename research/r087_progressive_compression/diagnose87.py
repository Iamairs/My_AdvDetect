"""Post-hoc explanations for the frozen operating points. No new detector scores."""
import csv

from pack87 import (FOLDER, exp, local, check, V, J, base, np, save, HERE, OUT,
                    read, write, digest)
from checks87 import restore
from report82 import panels, summary_groups, auc
from uncertainty86 import weights, bounds


def rows(name):
    with (FOLDER/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(name, result):
    save(FOLDER / name, result)


def audit(packs, cuts, limits):
    info = read(FOLDER / "replay.json")
    binding = dict(code=digest(HERE / "replay87.py"), detector=digest(HERE / "detect87.py"),
                   lock=digest(FOLDER / "lock.json"), source=digest(exp.DEST / "evaluation.json"))
    check(info["binding"] == binding and set(packs) == set(info["groups"]), "replay")
    for k, sha in info["files"].items():
        check(digest(FOLDER / k) == sha, k)
    for k, record in info["groups"].items():
        file = FOLDER / "groups" / (k+".npz")
        check(record["link"] == binding and digest(file) == record["sha"], k)
        with np.load(file, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["views"], packs[k]["views"])
            y = packs[k]["values"][:, J]
            for line in (cuts[J], limits[J]):
                np.testing.assert_array_equal(f["score"] > line, y > line)
            if k in V["quantized"]:
                keep = f["views_8bit"][:, 0] != packs[k]["label"]
                for r in rows("rounded.csv"):
                    if r["group"] != k:
                        continue
                    s = f["score_8bit" if r["form"] == "rounded" else "score"][keep]
                    check(int(r["n"]) == len(s) and int(r["tp5"]) == int(sum(s > limits[J]))
                          and int(r["fixed_tp"]) == int(sum(s > cuts[J])), k)
    check(len(rows("single.csv")) == V["single_chips"] * 2, "single chips")
    for r in rows("single.csv"):
        check(int(r["prediction_changed"]) == int(r["alarm_changed"]) == int(r["views_changed"]) == 0, r)
    check(sum(int(r["n"]) for r in rows("equivalence.csv")) == 13237, "cohort")


def diagnose(data, cuts, limits):
    all_rows, kept = [], []
    for group, p in data.items():
        switched = (p["views"][:, 1:] != p["pred"][:, None]).any(1)
        restored = (p["views"][:, 1:] == p["label"][:, None]).any(1)
        wrong = p["label"] != p["pred"]
        for name in V["methods_for_diagnostics"]:
            j = exp.NAMES.index(name)
            val = p["values"][:, j]
            hit = val > limits[j]
            fixed = val > cuts[j]
            all_rows.append(dict(group=group, method=name, n=len(hit), changes=int(sum(switched)),
                restored_if_wrong=int(sum(restored & wrong)), tp_roc=int(sum(hit)), fixed=int(sum(fixed)),
                stable=int(sum(~switched)), stable_hit=int(sum(hit & ~switched)),
                changed_hit=int(sum(hit & switched)), stable_fixed=int(sum(fixed & ~switched)),
                changed_fixed=int(sum(fixed & switched)), wrong=int(sum(wrong)),
                wrong_fixed=int(sum(wrong & fixed))))
    source_rows = []
    for src, attack, tag in panels():
        p = data[tag]
        stable = (p["views"][:, 1:] == p["pred"][:, None]).all(1)
        for name in V["methods_for_diagnostics"]:
            j = exp.NAMES.index(name)
            other = exp.NAMES.index("held_md" if name == "within_md" else "held_label")
            hit = p["values"][:, j] > limits[j]
            constant = p["values"][:, other] > limits[j]
            held = int(sum(constant)) if name in ("within_md", "within_path") else ""
            clean = data["normal"]
            ok = (clean["views"][:, 1:] == clean["pred"][:, None]).all(1)
            auc_stable = auc(clean["values"][ok, j], p["values"][stable, j]) if stable.any() else ""
            kept.append(dict(source=src, attack=attack, method=name, n=len(hit), n_static=stable.sum(),
                             hit_static=sum(stable & hit), hit=sum(hit), fixed_label_same_cut=held,
                             static_auc=auc_stable))
            if src == "resnet18":
                continue
            direct = data[attack]
            _, a, b = np.intersect1d(p["ids"], direct["ids"], return_indices=True)
            np.testing.assert_array_equal(p["label"][a], direct["label"][b])
            np.testing.assert_array_equal(p["scene"][a], direct["scene"][b])
            source_rows.append(dict(source=src, attack=attack, method=name, n=len(a),
                transfer=np.mean(hit[a]), direct=np.mean(direct["values"][b, j] > limits[j])))
    table("switches.csv", all_rows)
    table("stable.csv", kept)
    table("paired_sources.csv", source_rows)


def uncertainty(cut):
    cfg = V["bootstrap"]
    with np.load(FOLDER / "normal.npz", allow_pickle=False) as f:
        s, scene, fold = f["score"], f["scene"], f["fold"]
        np.testing.assert_array_equal(f["pred"], f["views"][:, 0])
        check(len(np.unique(f["ids"])) == 2425, "fold coverage")
        for r in rows("folds.csv"):
            if r["subset"] != "all":
                continue
            idx = np.ones(len(s), bool) if r["group"] == "pooled" else fold == int(r["group"][-1])
            check(int(r["n"]) == sum(idx) and int(r["fp"]) == sum(s[idx] > cut), r["group"])
    with np.load(FOLDER / "cal17.npz", allow_pickle=False) as f, np.load(OUT / "source.npz", allow_pickle=False) as src:
        cal, source = f["score"], src["cal17_scene"]
        np.testing.assert_array_equal(f["views"][:, 0], src["cal17_pred"])
    check(not set(source) & set(scene), "overlap")
    idx = np.argsort(cal)
    rng = np.random.default_rng(cfg["seed"])
    values = {"frozen": [], "recalibrated": []}
    for start in range(0, cfg["repeat"], cfg["chunk"]):
        n = min(cfg["chunk"], cfg["repeat"]-start)
        w = weights(source, n, int(rng.integers(2**31)))
        u = weights(scene, n, int(rng.integers(2**31)))
        rank = np.ceil((w.sum(1)+1)*(1-base.S["alpha"])).astype(int)
        pos = (np.cumsum(w[:, idx], 1) < rank[:, None]).sum(1)
        for key, t in (("frozen", cut), ("recalibrated", cal[idx[pos], None])):
            values[key].append((u * (s[None] > t)).sum(1) / u.sum(1))
    result = [dict(rule=k, **bounds(float(np.mean(s > cut)), np.concatenate(v))) for k, v in values.items()]
    table("uncertainty.csv", result)
    print("FPR", result, flush=True)


def main():
    data = restore(exp.DEST, dict(lock=digest(exp.DEST / "lock.json"),
                                  parent=digest(exp.prev.DEST / "evaluation.json")))
    record = read(exp.DEST / "lock.json")
    check(exp.NAMES == record["methods"], "methods")
    cuts = np.array(record["cuts"])
    limits = base.indices(data["normal"]["values"], base.S["alpha"])
    audit(data, cuts, limits)
    diagnose(data, cuts, limits)
    uncertainty(cuts[J])
    files = ["switches.csv", "stable.csv", "paired_sources.csv", "uncertainty.csv"]
    write(FOLDER / "diagnostics.json", dict(code=digest(HERE / "diagnose87.py"),
          replay=digest(FOLDER / "replay.json"), files={k: digest(FOLDER / k) for k in files}))


if __name__ == "__main__":
    main()
