"""Check a potential confound: the symmetric input change shrinks at pixel limits.

A descriptive calculation with archived images only. No forward pass and no
new cutoffs. Neither the controls nor the pair selection enter the detector.
"""
import sys
from mechanism91 import (ROOT, TARGET, Q, GATES, STAGES, np, load_scores, digest,
                         columns, check, read, save, equal_sides)
sys.path.insert(0, str(ROOT/"research"/"r093_activation_integration"))
from integrate93 import evaluation_inputs, old, hash_array


def main():
    run = load_scores(GATES)
    registry = read(GATES/"evaluation.json")
    amplitude = run[0]["amplitude"]/255.
    applied = {}
    rows, matched = [], []
    for tag, x, meta in evaluation_inputs(old.reader()):
        check(hash_array(x) == registry["groups"][tag]["identity"]["pixels"], tag)
        np.testing.assert_array_equal(meta["ids"], run[1][tag]["ids"])
        mag = np.minimum(np.minimum(x, 1.-x), amplitude).reshape(len(x), -1)
        # Every direction has the same RMS on a given image.
        rms = np.sqrt(np.mean(mag*mag, axis=1, dtype=np.float64))*255
        applied[tag] = rms
        rows.append(dict(group=tag, n=len(x), mean=rms.mean(), p05=np.quantile(rms, .05),
                         median=np.median(rms), p95=np.quantile(rms, .95),
                         capped=(mag < amplitude).mean()))
    save(TARGET/"gate_strength.csv", rows)
    for tag in applied:
        if tag in ("normal", "external"):
            continue
        order = [STAGES[0], STAGES[-1], "md_signed"]
        x, y = (np.column_stack([applied[k], columns(run, k, order)]) for k in (tag, "normal"))
        for dim in (1, 2):
            i, j, w = equal_sides(x[:, :dim], y[:, :dim], Q["match"]["each_side"])
            delta = x[i, None, :] - y[j]
            prob = (((delta > 0)+.5*(delta == 0))*w[:, :, None]).sum(1)
            np.testing.assert_allclose(prob[:, :dim], .5, atol=1.e-12)
            matched.append(dict(group=tag, anchors=dim, n=len(x), matched=len(i),
                                pairs=(w > 0).sum(), mean_abs_gap_rms=(np.abs(delta[:, :, 0])*w).sum(1).mean()
                                if len(i) else None, **dict(zip(["rms", *order], prob.mean(0) if len(i) else [None]*4))))
    save(TARGET/"gate_strength_matched.csv", matched)
    print("Rechecked", len(rows), "pixel hashes and", len(matched), "matching strata.")


if __name__ == "__main__":
    main()
