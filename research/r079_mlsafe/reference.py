"""Extend the original layer3 distances to untouched normal sets using the original thresholds."""
import numpy as np
import torch

from common79 import HERE, OUT, ROOT, MODEL, P, binding, d, networks, table
from inputs79 import external
from maps79 import map_batches


def descriptors(models, images, index):
    for pred, maps, pairs in map_batches(models, images):
        activation, gradient = pairs[index]
        weighted = activation * gradient.mean((2, 3), keepdim=True)
        fields = {"activation": activation, "cam": weighted.sum(1, keepdim=True).relu(),
                  "guided_cam": maps["guided"][:, index:index+1]}
        yield pred, {name: value.flatten(1) for name, value in fields.items()}


def centers(models, index):
    count = torch.zeros(len(models[0].classes), device="cuda", dtype=torch.long)
    totals = {}
    for pred, data in descriptors(models, d.clean("fit"), index):
        count += pred.bincount(minlength=len(count))
        for k, values in data.items():
            if k not in totals:
                totals[k] = values.new_zeros((len(count), values.shape[1]), dtype=torch.float64)
            totals[k].index_add_(0, pred, values.double())
    assert int(count.min()) > 0
    return {k: (v / count[:, None]).float() for k, v in totals.items()}


def main():
    torch.backends.cudnn.deterministic = True
    old = ROOT / P["reference"]
    meta = d.read(old.with_suffix(".json"))
    baseline = d.read_pack(old, binding())
    index = P["layers"].index(meta["config"]["layer"])
    models = networks()
    means = centers(models, index)
    cols = [list(baseline["names"]).index(key) for key in means]
    cuts = baseline["threshold"][cols]
    context = d.subset(MODEL, "external")
    ids = context["ids"][context["fold"] == meta["fold"]]
    inputs = {"cal": d.clean("cal17"), "normal": d.clean("normal")[baseline["normal_ids"]],
              "dev": d.clean("dev"), "external": external(ids)}
    assert [len(v) for v in inputs.values()] == [409, 818, 412, 1013]
    result = dict(names=np.array(list(means)), threshold=cuts, external_ids=ids)
    for group, images in inputs.items():
        scores, predictions = [], []
        for pred, data in descriptors(models, images, index):
            predictions.append(pred.cpu())
            scores.append(torch.stack([(v - means[k][pred]).norm(dim=1)
                                       for k, v in data.items()], 1).cpu())
        result[group] = torch.cat(scores).numpy()
        assert np.isfinite(result[group]).all()
        if group in ("cal", "normal"):
            reference = baseline[group][:, cols]
            np.testing.assert_allclose(result[group], reference, rtol=1e-4, atol=1e-6)
            if group == "cal":
                rank = int(np.ceil((len(reference)+1)*(1-P["alpha"]))) - 1
                current = np.sort(result[group], axis=0)[rank]
                assert np.array_equal(cuts, np.sort(reference, axis=0)[rank])
                np.testing.assert_array_equal(result[group] > current, reference > cuts)
                changed = (result[group] > cuts) != (reference > cuts)
                print("cut differences", current - cuts, "boundary flips", changed.sum(0))
                assert np.all(reference[changed] == np.broadcast_to(cuts, reference.shape)[changed])
                result["calibration_cut_replay"] = current
            else:
                np.testing.assert_array_equal(result[group] > cuts, reference > cuts)
        if group == "normal":
            np.testing.assert_array_equal(torch.cat(predictions).numpy(), baseline["normal_pred"])
        print(group, len(images), (result[group] > cuts).sum(0))
    d.store_pack(OUT / "reference.npz", result, dict(
        source=d.digest(old), code=d.digest(HERE / "reference.py"), **binding()))
    rows = []
    for j, key in enumerate(means):
        rows.append(dict(method=key, threshold=cuts[j],
                         dev_fpr=(result["dev"][:, j] > cuts[j]).mean(),
                         fixed_fpr=(result["normal"][:, j] > cuts[j]).mean(),
                         external_fpr=(result["external"][:, j] > cuts[j]).mean()))
    table(OUT / "reference.csv", rows)


if __name__ == "__main__":
    main()
