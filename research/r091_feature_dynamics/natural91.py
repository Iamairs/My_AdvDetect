"""Break normal false positives down by original classifier correctness, without fitting."""
from publish91 import RUNS, ROOT, DEST, csv, read, require, digest
import numpy as np


def split(run):
    d = ROOT/RUNS[run]
    info = read(d/"evaluation.json")
    require(digest(d/"lock.json") == info["lock"], run)
    pack = d/"scores"/"normal.npz"
    require(info["groups"]["normal"]["sha"] == digest(pack), pack)
    lock = read(d/"lock.json")
    with np.load(pack, allow_pickle=False) as data:
        x = data["values"]
        wrong = data["label"] != data["pred"]
        require(len(x) == 818 and wrong.sum() == 27 and len(np.unique(data["ids"])) == 818, run)
    with (d/"normal.csv").open(encoding="utf-8-sig", newline="") as f:
        by_name = {r["method"]: r for r in csv.DictReader(f) if r["group"] == "normal"}
    with (d/"summary.csv").open(encoding="utf-8-sig", newline="") as f:
        summaries = {r["method"]: r for r in csv.DictReader(f) if r["conditions"] == "eight"}
    cuts = np.sort(x, axis=0)[-(1+int(.05*len(x)))]
    rows = []
    for j, key in enumerate(lock["methods"]):
        base = by_name[key]
        summary = summaries[key]
        out = dict(run=run, method=key, classifier_correct_n=int((~wrong).sum()),
                   classifier_wrong_n=int(wrong.sum()), vs_natural_eight=summary["vs_natural"])
        for prefix, cut, field in [("roc5", cuts[j], "fp5"), ("fixed", lock["cuts"][j], "fixed_fp")]:
            fp = x[:, j] > cut
            require(int(fp.sum()) == int(base[field]), (run, key, field))
            out[prefix+"_correct_fp"] = int(fp[~wrong].sum())
            out[prefix+"_wrong_fp"] = int(fp[wrong].sum())
            out[prefix+"_correct_fpr"] = fp[~wrong].mean()
            out[prefix+"_wrong_fpr"] = fp[wrong].mean()
        require(out["fixed_wrong_fp"] == int(summary["natural_fp"]), (run, key))
        rows.append(out)
    return rows


def main():
    rows = [r for k in RUNS for r in split(k)]
    with (DEST/"error_strata.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows checked")
    for r in rows:
        if r["run"] == "r095" and r["method"] in ("drift_09", "md_signed"):
            print(r)


if __name__ == "__main__":
    main()
