"""Verify the existing development outputs and decompose the RMSE gap. No new predictions."""
from itertools import combinations

import numpy as np
import pandas as pd

from dev060 import DECISION, FOLDER, SCORES, identity
from fit060 import META, MODEL, REF
from model060 import D, INFO, K, V, check, digest, locked, read, write

DEST = FOLDER / "audit.json"


def build_pair_matrix():
    rows = []
    for i, j in combinations(range(K), 2):
        c = np.zeros((2, 2*K))
        c[0, i], c[0, j] = 1, -1
        c[1, K:] = c[0, :K]
        rows.append(c)
    return np.stack(rows)


def direct_nll(t, mu, cov, h, rho=None):
    """Construct 2x20 projection matrices; use logdet + solve instead of the scalar formula."""
    e = np.asarray(t-mu).reshape(len(t), -1)
    residual = (e @ h.transpose(0, 2, 1)).transpose(1, 0, 2)
    matrix = h @ cov.reshape(-1, 1, 2*K, 2*K) @ h.transpose(0, 2, 1)
    scale = np.sqrt(np.diagonal(matrix, axis1=2, axis2=3))
    if rho is not None:
        matrix[..., 0, 1] = matrix[..., 1, 0] = rho * scale.prod(-1)
    det, logdet = np.linalg.slogdet(matrix)
    check((det > 0).all(), "nonpositive covariance")
    solved = np.linalg.solve(matrix, residual[..., None])[..., 0]
    return np.log(2*np.pi) + (logdet+(solved*residual).sum(-1))/2, residual


def rms(v):
    return float(np.mean(v**2)**0.5)


def split(t):
    return t.mean(-1), (t[..., 0] - t[..., 1])/2


def inspect(panel, ref, table, stats):
    proj = build_pair_matrix()
    target = panel["target"]
    x = panel["features"]
    y = (target.reshape(len(x), -1) @ proj.transpose(0, 2, 1)).transpose(1, 0, 2)
    linear = (x-ref["offset"]) / ref["scale"] @ ref["beta"] + ref["bias"]
    head = (panel["mean"], panel["cov"])
    models = dict(network=(*head, None), linear=(linear, ref["linear_cov"], None),
                  constant=(ref["base"], ref["constant_cov"], None),
                  fixed=(*head, ref["rho"]), independent=(*head, 0.0),
                  shuffled=(panel["alt_mean"], panel["alt_cov"], None))
    verified, losses, parts, local = {}, {}, {}, {}
    _, base_diff = split(y)
    local["observed"] = np.sqrt(np.mean(base_diff**2, 1))*2
    for key, (mu, cov, rho) in models.items():
        nll, err = direct_nll(target, mu, cov, proj, rho)
        stored = panel["pair_"+key]
        np.testing.assert_allclose(err, stored[..., :2], rtol=0, atol=1e-11)
        values = nll.mean(1)
        np.testing.assert_allclose(values, table[key], rtol=0, atol=1e-10)
        np.testing.assert_allclose(values.mean(), stats.loc[key, "mean_pair_nll"], atol=1e-10, rtol=0)
        losses[key] = values
        pred = y-err
        c, d = split(err)
        _, pdiff = split(pred)
        std = stored[..., 2:4]
        z = err/std
        corr = np.asarray([np.corrcoef(a.T)[0, 1] for a in z.transpose(1, 0, 2)])
        local[key] = np.sqrt((pdiff**2).mean(1))*2
        np.testing.assert_allclose(np.mean(err**2), np.mean(c**2)+np.mean(d**2), atol=1e-12)
        parts[key] = dict(response_rmse=rms(err), common_rmse=rms(c), difference_rmse=rms(d),
                          predicted_full_gap=2*rms(pdiff), observed_full_gap=2*rms(base_diff),
                          relative_gap=rms(pdiff)/rms(base_diff),
                          directional_agreement=float((pdiff*base_diff > 0).mean()),
                          smaller_by_image=int((local[key] < local["observed"]).sum()),
                          predicted_positive=int((stored[..., 4] > 0).sum()),
                          standardized_error_correlation=float(np.corrcoef(z.reshape(-1, 2).T)[0, 1]),
                          empirical_negative_pairs=int((corr < 0).sum()),
                          mean_correlation=float(stored[..., 4].mean()),
                          gap_explained=1-(rms(d)/rms(base_diff))**2)
        verified[key] = float(values.mean())
    detail = pd.DataFrame(dict(ids=panel["ids"], scene=panel["scene"], **local))
    detail.to_csv(FOLDER / "differences.csv", index=False, encoding="utf-8")
    # Is the conclusion attributable to just one scene?
    drop_scene = {}
    for key in V["require_better"]:
        change = losses["network"]-losses[key]
        jackknife = [change[panel["scene"] != name].mean() for name in np.unique(panel["scene"])]
        drop_scene[key] = [float(min(jackknife)), float(max(jackknife))]
    a, b = parts["network"], parts["linear"]
    frac = ((a["difference_rmse"]**2 - b["difference_rmse"]**2) /
            (a["response_rmse"]**2 - b["response_rmse"]**2))
    d = np.array([np.mean(np.square(panel["pair_"+k][..., 0]-panel["pair_"+k][..., 1]))/4
                  for k in ("network", "linear")])
    np.testing.assert_allclose(frac, (d[0]-d[1]) / np.mean(panel["pair_network"][..., :2]**2 -
                                                           panel["pair_linear"][..., :2]**2))
    # Deterministic illustration only. Take the upper median image and its largest measured difference.
    i = int(np.argsort(local["observed"])[len(table)//2])
    j = int(np.abs(base_diff[i]).argmax())
    labels = [INFO["classes"][k] for k in np.flatnonzero(proj[j, 0])]
    example = dict(id=int(panel["ids"][i]), labels=labels, observed=y[i, j].tolist(),
                   **{k: (y[i, j]-panel["pair_"+k][i, j, :2]).tolist() for k in ("network", "linear")})
    return dict(verified=verified, parts=parts, leave_one_scene_out=drop_scene,
                network_smaller_than_linear=int((detail.network < detail.linear).sum()),
                difference_fraction=float(frac), example=example, conditions=len(models)*base_diff.size,
                observed_correlation=float(np.corrcoef(y.reshape(-1, 2).T)[0, 1]))


def main():
    decision = read(DECISION)
    check(decision["trained"] == digest(META) and decision["responses"] == digest(SCORES), "dev binding")
    check(decision["code"] == identity() and decision["summary"] == digest(FOLDER/"summary.csv"), "code")
    train = read(META)
    check(train["weights"] == digest(MODEL) and train["reference"] == digest(REF), "fitted state")
    old = read(locked("fit.json"))
    check(old["fit"] == train["train"]["ids"] and old["dev"] == decision["data"]["ids"], "indices")
    record = pd.read_csv(FOLDER/"per_image.csv", encoding="utf-8")
    stats = pd.read_csv(FOLDER/"summary.csv", encoding="utf-8").set_index("method")
    with np.load(REF, allow_pickle=False) as f, np.load(SCORES, allow_pickle=False) as g:
        ref, panel = dict(f), dict(g)
    for k in ("ids", "scene"):
        np.testing.assert_array_equal(panel[k], record[k])
        np.testing.assert_array_equal(panel[k], decision["data"][k])
    check(len(record) == D["dev"] and not set(record.scene) & set(train["train"]["scene"]), "split")
    result = inspect(panel, ref, record, stats)
    check(decision["go"] == all(result["verified"]["network"] < result["verified"][key]
                                for key in V["require_better"]), "decision")
    write(DEST, dict(**result, script=digest(__file__), decision=digest(DECISION)))
    print("recomputed", result["conditions"], "paired log likelihoods")
    for key in ("network", "linear"):
        print(key, result["parts"][key])
    print("leave one scene out", result["leave_one_scene_out"])
    print("difference fraction", result["difference_fraction"], result["example"])


if __name__ == "__main__":
    main()
