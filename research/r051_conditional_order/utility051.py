"""Post-hoc comparisons of fixed decisions and local vs image-wide weighting."""
import numpy as np
from scipy.special import expit

from common051 import E, Q, TAGS, require, data, setup, select_images, save_table
from capture051 import load
from scores051 import read_scores
from order051 import trained, predict
from evaluate051 import cut, summarize

K = max(Q["counts"])
PRIMARY = E["primary"]


def weight_controls(raw, corrected, logits, diff):
    valid = diff != 0
    values = expit(-np.sign(diff) * logits.astype(float)) * valid
    # Raw assigns 1/2 to every non-tie. Preserve direction counts, replacing every
    # non-tie weight in an image by the mean weight on non-ties of that image.
    scale = 2 * values.sum(1) / np.maximum(valid.sum(1), 1)
    return dict(weight_mean=scale/2, image_weighted=scale*raw,
                normalized_local=np.divide(corrected, scale, out=np.zeros_like(corrected), where=scale>0))


def decomposition(tag, normal, model):
    r = load(tag, K)
    a = read_scores(tag, K)
    x, ix = select_images(tag, normal)
    require(np.array_equal(ix, r["index"]), tag)
    logits, diff = predict(model, x, r["coords"])
    a.update(weight_controls(a["raw_max"], a[PRIMARY], logits, diff))
    return a


def intersections(first, second):
    first, second = np.asarray(first, bool), np.asarray(second, bool)
    require(first.shape == second.shape and first.ndim == 1, "different sample sets")
    return dict(n=len(first), both=(first & second).sum(), primary_only=(first & ~second).sum(),
                reference_only=(~first & second).sum(), neither=(~first & ~second).sum())


def overlap(items):
    for basis in ("calibration", "normal"):
        for alpha in E["fpr"]:
            def threshold(m):
                return cut(items[basis][m], alpha, basis == "calibration")
            for reference in ("b_raw_pred", "a_pos_pred", "raw_max", "surprise", "gap"):
                t, b = threshold(PRIMARY), threshold(reference)
                for tag in ["normal", *TAGS]:
                    a = items[tag]
                    idx = a["success"] if tag in TAGS else slice(None)
                    result = intersections(a[PRIMARY][idx] > t, a[reference][idx] > b)
                    yield dict(basis=basis, alpha=alpha, reference=reference, tag=tag, **result)


def main():
    setup()
    normal, model = data.clean("normal"), trained()
    items = {t:decomposition(t, normal, model) for t in Q["priority"]}
    keys = ["raw_max", "weight_mean", "image_weighted", "normalized_local", PRIMARY]
    summarize(items, keys, "weight")
    df = save_table("overlap", list(overlap(items)))
    print(df[(df.basis=="calibration") & (df.alpha==E["fpr"][0])
             & (df.reference=="b_raw_pred")].to_string(index=False))


if __name__ == "__main__":
    main()
