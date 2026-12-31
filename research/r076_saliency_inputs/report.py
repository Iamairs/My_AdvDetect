"""Report identical held-out negatives for all signals and attack conditions."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from extract import CFG, OUT, MODEL, d


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(neg, pos, threshold):
    labels = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    scores = np.r_[neg, pos]
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return dict(auc=roc_auc_score(labels, scores),
                tpr_at_05=tpr[fpr <= CFG["alpha"]].max(),
                fixed_tpr=np.mean(pos > threshold))


def main():
    data = d.read_pack(OUT / "scores.npz", dict(
        config=CFG, code=d.digest(Path(__file__).with_name("extract.py")),
        manifest=d.P["manifest"], model=d.inventory(MODEL)[1]["checkpoint_sha256"]))
    ids = data["normal_ids"]
    wrong = data["normal_pred"] != d.labels("normal")[ids]
    assert np.all(np.diff(ids) > 0)
    summary, details = [], []
    for j, name in enumerate(data["names"]):
        threshold = data["threshold"][j]
        clean = data["normal"][:, j]
        fp = clean > threshold
        base = dict(signal=name, threshold=threshold, fpr=fp.mean(), fp=fp.sum(),
                    normal_n=len(clean), wrong_fp=fp[wrong].sum(), wrong_n=wrong.sum(),
                    cal_fp=(data["cal"][:, j] > threshold).sum())
        scores = []
        for tag in d.TAGS:
            adv = data[tag][:, j]
            idx = np.searchsorted(ids, data[tag + "_ids"])
            np.testing.assert_array_equal(ids[idx], data[tag + "_ids"])
            assert not wrong[idx].any()
            row = compare(clean, adv, threshold)
            paired = compare(clean[idx], adv, threshold)
            row.update(paired_auc=paired["auc"], paired_tpr_at_05=paired["tpr_at_05"])
            scores.append(row)
            details.append(dict(signal=name, attack=tag, n=len(adv), **row))
        summary.append(dict(**base, **{k: np.mean([s[k] for s in scores]) for k in row}))
        print(f"{name:22} {summary[-1]['auc']:.4f} {summary[-1]['tpr_at_05']:.4f} "
              f"{base['fpr']:.4f} {summary[-1]['fixed_tpr']:.4f} {base['wrong_fp']}")
    write_csv("summary.csv", summary)
    write_csv("attacks.csv", details)


if __name__ == "__main__":
    main()
