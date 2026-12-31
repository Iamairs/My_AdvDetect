"""Diagnostics only. Reuse the two original cutoffs on additional clean scenes."""
import csv
from model82 import (P, OUT, HERE, np, archive, reader, pack_pixels, score, indices, S, check,
                     read, digest, write)
from pixel82 import setup, frozen, prepare, predict, DEST, Cooler


def main():
    setup()
    net, par, rms, cuts = frozen()
    cal = np.r_[par["cut"], cuts]
    inv, d = archive.inventory(), reader()
    classes = d.manifest()["class_names"]
    full = archive.load("normal", inv, evaluation=True)
    archive.validate(full, archive.load("head",inv))
    b = pack_pixels("normal", d.clean("normal"), full, inv)
    pix = predict(net, prepare(b, full["signed"], par, rms)[0], Cooler())
    obs = np.c_[score(b, full, par), pix]
    fold = full["fold"]
    ix = fold == S["fold"]
    with np.load(OUT/"scores"/"normal.npz") as l, np.load(DEST/"scores.npz") as p:
        np.testing.assert_array_equal(full["ids"][ix], l["ids"])
        repeated = np.c_[l["values"], p["normal"]]
        np.testing.assert_allclose(obs[ix], repeated, atol=1e-6, rtol=1e-6)
        obs[ix] = repeated
    test = indices(obs[ix], S["alpha"])
    scene_sets = [set(full["scene"][fold==i]) for i in range(3)]
    check(sum(map(len, scene_sets)) == len(set.union(*scene_sets)), "overlapping scenes")
    all_methods = P["scores"] + read(DEST/"lock.json")["scores"]
    rows = []
    split = archive.load("cal17", inv)
    with np.load(OUT/"source_scores.npz") as l, np.load(DEST/"source.npz") as p:
        cv = np.c_[l["cal17"], p["cal17"]]
    for tag, data, pk in [("cal17",cv,split),
                          *((f"fold{i}",obs[fold==i],{k:v[fold==i] for k,v in full.items()})
                            for i in range(3))]:
        for label, name in enumerate(classes + ["all"]):
            mask = pk["label"]==label if name!="all" else np.ones(len(data),bool)
            ok = pk["label"][mask] == pk["pred"][mask]
            for col, method in enumerate(all_methods):
                v = data[mask, col]
                rows.append(dict(group=tag, vehicle=name, method=method, n=len(v),
                                 median=np.median(v), p95=np.percentile(v,95),
                                 correct=ok.sum(), cal_fp=(v>cal[col]).sum(),
                                 cal_correct_fp=(v[ok]>cal[col]).sum(),
                                 roc_fp=(v>test[col]).sum(), roc_correct_fp=(v[ok]>test[col]).sum(),
                                 zero_fp=(v>0).sum() if "difference" in method else ""))
                if name in ("2S1","all") and method in ("log_difference","difference"):
                    print(tag, name, method, "n",len(v),"median",round(np.median(v),6),
                          "fixed",sum(v>cal[col]),"roc",sum(v>test[col]),"correct",sum(v[ok]>test[col]))
    with (OUT/"normal_by_vehicle.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(OUT/"normal_all.npz", values=obs, ids=full["ids"], scene=full["scene"],
                        pred=full["pred"], label=full["label"], fold=fold)
    write(OUT/"normal_all.json", dict(code=digest(HERE/"normal82.py"),
          lock=digest(DEST/"lock.json"), scores=digest(OUT/"normal_all.npz"),
          summary=digest(OUT/"normal_by_vehicle.csv"), test=test.tolist(), cal=cal.tolist()))


if __name__ == "__main__":
    main()
