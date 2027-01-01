"""Pair direct and transferred positives on the same receiver and underlying clean image."""
import numpy as np

from common88 import (OUT, HERE, DATASETS, S, scope, digest, write, read, save, check, cuts)
from intervals88 import weights, B
from report88 import read_groups, splits
from transfer88 import SRC, DEST, T
from audit88 import table, compare


def compare_pair(ds, name, direct, source, tag, info, record):
    neg = direct["normal"]
    baseline = source[tag]
    positions = np.searchsorted(neg["ids"], baseline["ids"])
    y = baseline["label"]
    ok = (neg["views"][positions, 0] == y) & (neg["archived"][positions] == y)
    file = DEST / ds / name / (tag+".npz")
    meta = file.with_suffix(".json")
    check(info["files"][ds+"/"+name+"/"+tag] == digest(meta) and read(meta)["sha"] == digest(file), tag)
    with np.load(file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], baseline["ids"][ok])
        errors = f["views"][:, 0] != y[ok]
        ids = f["ids"][errors]
        scores = f["values"][errors, 0]
    direct_sample = direct[tag]
    lookup = {k: i for i, k in enumerate(direct_sample["ids"])}
    mask = np.array([k in lookup for k in ids], bool)
    match = np.array([lookup[k] for k in ids[mask]], int)
    check(len(match) > 0, tag)
    a = direct_sample["values"][match, 0]
    b = scores[mask]
    t = cuts(neg["values"][:, 0])
    orig = source["normal"]["values"][:, 0]
    source_cut = cuts(orig)
    compare(record, dict(n=len(scores), eligible=ok.sum(), joint_direct=len(a), direct_same=(a > t).mean(),
            transfer_same=(b > t).mean(), tpr5=(scores > t).mean(),
            source_same_pixels=(baseline["values"][ok][errors, 0] > source_cut).mean()))
    return dict(scene=direct_sample["scene"][match], direct=a, transfer=b)


def interval(ds, pair):
    w, location = weights(ds, pair)
    neg = pair["normal"]["values"][:, 0]
    order = np.argsort(neg)
    both = []
    for first in range(0, len(w), B["chunk"]):
        mass = w[first:first+B["chunk"]]
        nw = mass[:, location["normal"][order]]
        n = nw.sum(1)
        r = n-np.floor(S["alpha"]*n)
        idx = (nw.cumsum(1) < r[:, None]).sum(1)
        t = neg[order[idx]]
        temp = []
        for tag, sample in pair.items():
            if tag == "normal":
                continue
            v = mass[:, location[tag]]
            total = v.sum(1)
            check(total.min() > 0, tag)
            temp.append(np.stack([(v * (sample[field] > t[:, None])).sum(1) / total
                                  for field in ("direct", "transfer")], 1))
        both.append(np.mean(temp, 0))
    direct, transfer = np.vstack(both).T
    gap = direct-transfer
    low, high = np.percentile(gap[1:], [2.5, 97.5])
    return dict(direct=direct[0], transfer=transfer[0], gap=gap[0], low=low, high=high)


def main():
    info = read(DEST / "results.json")
    check(digest(OUT / "transfer.csv") == info["table"], "transfer")
    rows = table("transfer.csv", "dataset", "target", "condition")
    summary = []
    for ds in DATASETS:
        source = read_groups(ds, SRC)[0]
        for name in scope(ds)["targets"]:
            if name == SRC:
                continue
            direct = read_groups(ds, name)[0]
            pair = dict(normal=direct["normal"])
            for tag in splits(ds)[T["panel"]]:
                pair[tag] = compare_pair(ds, name, direct, source, tag, info, rows[ds, name, tag])
            n = sum(len(s["direct"]) for k, s in pair.items() if k != "normal")
            result = interval(ds, pair)
            print(ds, name, n, np.round(np.array(list(result.values()))*100, 2), flush=True)
            summary.append(dict(dataset=ds, source=SRC, target=name, n=n, **result))
    save("transfer_pairs.csv", summary)
    write(DEST / "intervals.json", dict(table=digest(OUT / "transfer_pairs.csv"), config=B,
          code=digest(HERE / "paired88.py"), result=digest(DEST / "results.json")))


if __name__ == "__main__":
    main()
