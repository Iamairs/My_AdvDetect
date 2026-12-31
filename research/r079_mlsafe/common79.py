"""Common data boundaries for both protocols. Only the paper baseline uses training attacks."""
from pathlib import Path
import csv
import sys

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/r046_conditional_direction"))
import study as d
from inputs79 import classifier, external, guided_copy


P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
MODEL = P["model"]
d.P["thermal"] = P["thermal"]
torch.set_num_threads(3)
pace = d.Pace()
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def networks():
    net = classifier(MODEL).cuda().eval().requires_grad_(False)
    return net, guided_copy(net)


def binding():
    return dict(model=d.inventory(MODEL)[1]["checkpoint_sha256"], manifest=d.P["manifest"])


def test_groups():
    prior = d.read_pack(ROOT / P["reference"], binding())
    test_fold = d.read((ROOT / P["reference"]).with_suffix(".json"))["fold"]
    normal = d.clean("normal")
    for tag in ["normal", "external", *d.TAGS]:
        meta = d.subset(MODEL, tag)
        if tag == "external":
            ids = meta["ids"][meta["fold"] == test_fold]
            x = external(ids)
            assert len(x) == len(ids) == 1013
            yield tag, ids, x, None
            continue
        ids = prior[tag + "_ids"]
        positions = {int(k): i for i, k in enumerate(meta["ids"])}
        take = np.array([positions[int(k)] for k in ids])
        assert (meta["fold"][take] == test_fold).all()
        if tag == "normal":
            x = normal[ids]
        else:
            assert meta["success"][take].all()
            x = d.cached(MODEL, tag, normal)[take]
        yield tag, ids, x, prior[tag + "_pred"]


def table(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def calibrate(scores):
    matrix = np.column_stack(list(scores.values()))
    assert len(matrix) == 409 and np.isfinite(matrix).all()
    rank = int(np.ceil((len(matrix) + 1) * (1 - P["alpha"]))) - 1
    return dict(cal=matrix, threshold=np.sort(matrix, axis=0)[rank], names=np.array(list(scores)))


def save_scores(folder, data, meta):
    dest = OUT / folder
    dest.mkdir(parents=True, exist_ok=True)
    normal_ids = data["normal_ids"]
    wrong = data["normal_pred"] != d.labels("normal")[normal_ids]
    assert len(wrong) == 818 and wrong.sum() == 27
    data["wrong"] = wrong
    d.store_pack(dest / "scores.npz", data, dict(
        **binding(), config=P, info=meta, reference=d.digest(ROOT / P["reference"]),
        scripts={f.name: d.digest(f) for f in HERE.glob("*.py")},
        max_temperature=pace.maximum, torch=str(torch.__version__)))
    details, summary = [], []
    for j, name in enumerate(data["names"]):
        cut = data["threshold"][j]
        clean = data["normal"][:, j]
        values = []
        for tag in d.TAGS:
            adv = data[tag][:, j]
            labels = np.r_[np.zeros(len(clean)), np.ones(len(adv))]
            scores = np.r_[clean, adv]
            fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
            row = dict(auc=roc_auc_score(labels, scores),
                       tpr05=tpr[fpr <= P["alpha"]].max(), fixed_tpr=(adv > cut).mean())
            values.append(row)
            details.append(dict(signal=name, attack=tag, n=len(adv), hits=(adv > cut).sum(), **row))
        flagged = clean > cut
        entry = dict(signal=name, threshold=cut, normal_n=len(clean), fp=flagged.sum(),
                     fixed_fpr=flagged.mean(), external_fpr=(data["external"][:, j] > cut).mean(),
                     wrong_fp=flagged[wrong].sum(), wrong_n=wrong.sum(),
                     **{k: np.mean([v[k] for v in values]) for k in values[0]})
        summary.append(entry)
        print(name, *(f"{entry[k]:.4f}" for k in ("auc", "tpr05", "fixed_fpr", "external_fpr")))
    table(dest / "summary.csv", summary)
    table(dest / "attacks.csv", details)


def evaluate(folder, calibration, score, meta):
    data = calibrate(calibration)
    for tag, ids, images, expected in test_groups():
        pred, scores = score(images)
        if expected is not None:
            np.testing.assert_array_equal(pred, expected)
        assert list(scores) == list(data["names"])
        data[tag] = np.column_stack(list(scores.values()))
        assert np.isfinite(data[tag]).all() and len(ids) == len(data[tag])
        data[tag + "_ids"] = ids
        data[tag + "_pred"] = pred
        print(tag, len(ids), flush=True)
    save_scores(folder, data, meta)
