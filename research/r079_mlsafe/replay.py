"""Replay the original frozen checkpoints with deterministic convolution, including the 17° holdout."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common79 import HERE, P, OUT, d, networks, table, test_groups, pace
from maps79 import map_batches
from normal import TextureCNN, normalize
from paper import LeNet, predict
from profile79 import anomaly
from texture79 import features


def reload_state(folder):
    dest = OUT / folder
    info = d.read(dest / "scores.json")
    path = d.checked(dest / "heads.pt", info["info"]["heads"])
    return torch.load(path, map_location="cpu", weights_only=True)


def lenet(weights):
    net = LeNet(weights["center"].shape[0])
    net.load_state_dict(weights)
    return net.eval().requires_grad_(False)


class Replay:
    def __init__(self):
        self.models = networks()
        self.paper = reload_state("paper")
        self.bounds = {k: v.cuda() for k, v in self.paper["bounds"].items()}
        self.heads = {k: lenet(s) for k, s in self.paper["heads"].items()}
        self.single = {k: (i, lenet(s)) for k, (i, s) in reload_state("layers").items()}
        normal = reload_state("normal")
        self.profiles = normal["profiles"]
        self.scales = {k: v.cuda() for k, v in normal["scales"].items()}
        self.learned = {}
        for key, state in normal["heads"].items():
            net = TextureCNN(key.rsplit("_", 1)[0], len(self.models[0].classes))
            net.load_state_dict(state)
            self.learned[key] = net.eval().requires_grad_(False).cuda()

    def __call__(self, images):
        predictions, texture = [], []
        cnn = {key: [] for key in self.learned}
        for pred, maps, pairs in map_batches(self.models, images, raw_convs=True):
            predictions.append(pred.cpu())
            texture.append({k: features(v, self.bounds[k]).cpu() for k, v in maps.items()})
            inputs = dict(guided_cam=maps["guided"], cam=maps["cam"],
                          activation=[a for a, _ in pairs], gradient=[g for _, g in pairs],
                          weighted=[a * g.mean((2, 3), keepdim=True) for a, g in pairs])
            normalize(inputs, self.scales)
            for key, head in self.learned.items():
                pace()
                cnn[key].append(head(inputs)[1].cpu())
        pred = torch.cat(predictions).numpy()
        values = {k: torch.cat([v[k] for v in texture]) for k in self.bounds}
        paper = predict(values, pred, self.paper["center"], self.paper["profiles"], self.heads)
        layers = {key: head(values["guided"][:, i:i+1]).numpy() for key, (i, head) in self.single.items()}
        normal = {key: anomaly(torch.cat(x), pred, self.profiles[key]) for key, x in cnn.items()}
        return pred, {"paper": paper, "layers": layers, "normal": normal}


def compare(folder, data, repeat):
    rows, changes = [], []
    unseen = np.array([r["model_split"] == "val" for r in d.records()["dev"]])
    assert len(unseen) == len(repeat["dev"]) == 412
    for j, name in enumerate(data["names"]):
        cut = data["threshold"][j]
        hit = repeat["dev"][:, j] > cut
        rows.append(dict(protocol=folder, signal=name, n=len(hit), fp=hit.sum(), fpr=hit.mean(),
                         classifier_train_n=(~unseen).sum(), classifier_train_fp=hit[~unseen].sum(),
                         classifier_val_n=unseen.sum(), classifier_val_fp=hit[unseen].sum()))
        changed = {}
        for group in ["normal", "external", *d.TAGS]:
            original = data[group][:, j] > cut
            replayed = repeat[group][:, j] > cut
            changed[group] = int(np.sum(original != replayed))
        difference = []
        for scores in (data, repeat):
            normal = np.sort(scores["normal"][:, j])
            threshold = normal[-1-int(P["alpha"] * len(normal))]
            per_attack = []
            for tag in d.TAGS:
                adv = scores[tag][:, j]
                truth = np.r_[np.zeros(len(normal)), np.ones(len(adv))]
                per_attack.append([roc_auc_score(truth, np.r_[normal, adv]), (adv > threshold).mean()])
            difference.append(np.mean(per_attack, axis=0))
        auc, tpr = difference[1] - difference[0]
        rank = int(np.ceil((len(data["cal"]) + 1) * (1 - P["alpha"]))) - 1
        changes.append(dict(protocol=folder, signal=name, auc_diff=auc, tpr05_diff=tpr,
                            cut_diff=np.sort(repeat["cal"][:, j])[rank]-cut,
                            total_changed=sum(changed.values()), **changed))
    return rows, changes


def main():
    torch.backends.cudnn.deterministic = True
    records = d.records()
    split = [set(x["parent_scene"] for x in records[k]) for k in ("fit", "cal17", "dev", "normal")]
    assert len(set.union(*split)) == sum(map(len, split))
    replay = Replay()
    original = {k: d.read_pack(OUT / k / "scores.npz") for k in ("paper", "layers", "normal")}
    results = {k: {} for k in original}

    def score(tag, images, expected=None):
        pred, scores = replay(images)
        if expected is not None:
            np.testing.assert_array_equal(pred, expected)
        for folder, group in scores.items():
            assert list(group) == list(original[folder]["names"])
            matrix = np.column_stack(list(group.values()))
            assert np.isfinite(matrix).all()
            results[folder][tag] = matrix
        print("replay", tag, len(images), flush=True)

    calibration = d.clean("cal17")
    score("cal", calibration)
    score("second_pass", calibration)
    for data in results.values():
        np.testing.assert_array_equal(data["cal"], data.pop("second_pass"))
    score("dev", d.clean("dev"))
    for tag, ids, images, expected in test_groups():
        for group in original.values():
            np.testing.assert_array_equal(group[tag + "_ids"], ids)
        score(tag, images, expected)
    same, differences = [], []
    for folder, data in original.items():
        rows, changes = compare(folder, data, results[folder])
        same.extend(rows)
        differences.extend(changes)
        d.store_pack(OUT / folder / "replay.npz", results[folder],
                     dict(source=d.digest(OUT / folder / "scores.npz"), code=d.digest(HERE / "replay.py")))
    table(OUT / "same_elevation.csv", same)
    table(OUT / "replay.csv", differences)
    print("total changed alarms", sum(r["total_changed"] for r in differences))


if __name__ == "__main__":
    main()
