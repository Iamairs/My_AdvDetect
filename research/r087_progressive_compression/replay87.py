"""Run the exported detector on identical chips, plus normal folds and the two 8-bit controls."""
import time

from pack87 import (FOLDER, exp, local, load, run, compare, check, V, J, base, torch, np, save, HERE,
                    read, write, digest)
from checks87 import restore, FIELDS
from local87 import pixels, transfer_manifest, hash_array
from detect87 import Detector
from report82 import auc


def table(name, rows):
    save(FOLDER / name, rows)


def normal_check(model, d, normal, reference, cut, pace):
    inv = base.archive.inventory()
    info = base.prev.archived("normal", inv, base.archive.load("head", inv), evaluation=True)
    np.testing.assert_array_equal(info["ids"], np.arange(len(normal)))
    np.testing.assert_array_equal(info["label"], d.labels("normal"))
    groups = {}
    score = np.empty(len(normal), dtype=np.float32)
    views = np.empty((len(normal), local.A["draws"]+1), dtype=np.int64)
    for fold in V["folds"]:
        ii = np.flatnonzero(info["fold"] == fold)
        groups["fold"+str(fold)] = ii
        obs = run(model, normal[ii], pace)
        if fold == base.S["fold"]:
            np.testing.assert_array_equal(info["ids"][ii], reference["ids"])
            compare(obs, reference, cut)
        score[ii], views[ii] = obs["score"], obs["views"]
        print("normal", fold, int(sum(score[ii] > cut)), "/", len(ii), flush=True)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(groups.values()))), info["ids"])
    np.testing.assert_array_equal(views[:, 0], info["pred"])
    records = []
    groups["pooled"] = np.arange(len(normal))
    for name, ii in groups.items():
        y = info["label"][ii]
        changed = (views[ii, 1:] != views[ii, :1]).any(1)
        wrong = y != views[ii, 0]
        subsets = {"all": np.ones_like(wrong), "wrong": wrong, "correct": ~wrong,
                   "switched": changed, "stable": ~changed}
        subsets.update({v: y == j for j, v in enumerate(local.prior.INFO["classes"])})
        for key, mask in subsets.items():
            if not mask.any():
                continue
            s = score[ii[mask]]
            records.append(dict(group=name, subset=key, n=len(s), fp=int(sum(s > cut)), fpr=np.mean(s > cut),
                                changed=changed[mask].sum(), wrong=wrong[mask].sum(), threshold=cut))
    table("folds.csv", records)
    np.savez_compressed(FOLDER / "normal.npz", score=score, views=views, fold=info["fold"],
                        **{k: info[k] for k in FIELDS})
    return score, views


def single_check(normal, s, labels, cut):
    idx = np.linspace(0, len(normal)-1, V["single_chips"], dtype=int)
    records = []
    for device in ("cuda", "cpu"):
        m = Detector(FOLDER, device)
        for i in idx:
            start = time.perf_counter()
            result = m.detect(normal[i:i+1])
            elapsed = time.perf_counter()-start
            records.append(dict(device=device, idx=i, expected=s[i], actual=result["score"],
                                relative=abs(result["score"]/float(s[i])-1), seconds=elapsed,
                                prediction_changed=int(result["prediction"] != local.prior.INFO["classes"][labels[i, 0]]),
                                alarm_changed=int(result["alarm"] != bool(s[i] > cut)),
                                views_changed=int(result["changed_views"] != (labels[i, 0] != labels[i, 1:]).sum())))
        print(device, "single checks", len(idx), flush=True)
    table("single.csv", records)


def main():
    model, cut = load()
    exp.prepare()
    link = dict(lock=digest(exp.DEST / "lock.json"), parent=digest(exp.prev.DEST / "evaluation.json"))
    data = restore(exp.DEST, link)
    hashes = read(exp.DEST / "evaluation.json")["groups"]
    d = base.old.reader()
    normal, manifest, pace = d.clean("normal"), transfer_manifest(d), d.Pace()
    roc = base.indices(data["normal"]["values"], base.S["alpha"])[J]
    s, views = normal_check(model, d, normal, data["normal"], cut, pace)
    single_check(normal, s, views, cut)
    out = FOLDER / "groups"
    out.mkdir(exist_ok=True)
    summary, quant, files = [], [], {}
    version = dict(code=digest(HERE / "replay87.py"), detector=digest(HERE / "detect87.py"),
                   lock=digest(FOLDER / "lock.json"), source=digest(exp.DEST / "evaluation.json"))
    for tag, raw in data.items():
        file = out / (tag+".npz")
        side = file.with_suffix(".json")
        if side.exists():
            info = read(side)
            check(info["link"] == version and info["sha"] == digest(file), tag)
            with np.load(file, allow_pickle=False) as f:
                obs = dict(f)
        else:
            x = pixels(tag, raw, d, normal, manifest)
            check(hash_array(x) == hashes[tag]["pixels"], tag)
            obs = run(model, x, pace)
            if tag in V["quantized"]:
                grid = read(FOLDER / "lock.json")["grid"]
                rounded = np.rint(x*grid).astype(np.float32)/grid
                result = run(model, rounded, pace)
                obs.update({k+"_8bit": v for k, v in result.items()})
            np.savez_compressed(file, **obs)
            info = dict(link=version, sha=digest(file), pixels=hash_array(x))
            write(side, info)
        files[tag] = info
        error = compare(obs, raw, cut)
        r, n = raw["values"][:, J], obs["score"]
        summary.append(dict(group=tag, n=len(n), max_relative=error, different_roc=np.sum((r > roc) != (n > roc)),
                            different_fixed=np.sum((r > cut) != (n > cut)), peak=pace.maximum))
        print(tag, len(n), "maximum relative error", round(error, 7), flush=True)
        if tag in V["quantized"]:
            same = obs["views_8bit"][:, 0] != raw["label"]
            for key, arr in (("float", n), ("rounded", obs["score_8bit"])):
                y = arr[same]
                quant.append(dict(group=tag, form=key, n_original=len(n), n=len(y), tp5=sum(y > roc),
                                  fixed_tp=sum(y > cut), auroc=auc(data["normal"]["values"][:, J], y)))
    table("equivalence.csv", summary)
    table("rounded.csv", quant)
    exports = ["equivalence.csv", "rounded.csv", "single.csv", "normal.npz", "folds.csv"]
    write(FOLDER / "replay.json", dict(binding=version, groups=files, files={k:digest(FOLDER / k) for k in exports}))
    print("verified", sum(t["n"] for t in summary), "ROC differences", sum(t["different_roc"] for t in summary))


if __name__ == "__main__":
    main()
