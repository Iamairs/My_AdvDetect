"""Post-hoc analysis of locked predictions. True labels never enter the detector."""
from common83 import (P, C, OUT, HERE, S, archive, old, torch, np, indices, read, write, save,
                      digest, standardized)
from report83 import collect
from paths83 import SCORES
from evaluate83 import select, DIRECT
from calibrate83 import frozen


def replay_free(net, par, data, diag):
    """Independent NumPy forward and gradient; compare the winning class to the true class offline."""
    l1, b1, l2, b2 = [v.detach().numpy() for v in net.parameters()]
    h0, y = standardized(data, par)
    h = h0.copy()
    lo = -par["deep_mean"] / par["deep_sd"]
    original = (h * par["deep_sd"] + par["deep_mean"]) @ par["weight"].T + par["bias"]
    pred = original.argmax(1)
    np.testing.assert_array_equal(pred, data["pred"])
    ids = np.arange(len(h))
    for k in range(C["steps"] + 1):
        a = h @ l1.T + b1
        s = 1. / (1. + np.exp(-a))
        err = (a * s) @ l2.T + b2 - y
        np.testing.assert_allclose((err**2).mean(1), diag["errors"][:, 0, k], atol=1e-11, rtol=1e-9)
        if k == C["steps"]:
            break
        g = ((err @ l2) * (s * (1. + a * (1. - s)))) @ l1
        h = np.maximum(h - par["step"] * g, lo)
        z = (h * par["deep_sd"] + par["deep_mean"]) @ par["weight"].T + par["bias"]
        delta = z - original
        np.testing.assert_allclose(diag["free_drop"][:, k], delta.mean(1) - delta[ids, pred], atol=1e-11)
        np.testing.assert_array_equal(diag["free_flip"][:, k], z.argmax(1) != pred)
    true = data["label"]
    return (original[ids, pred] - original[ids, true], delta[ids, true] - delta[ids, pred],
            z.argmax(1) == true)


def main():
    cuts, packs = collect()
    net, par, _ = frozen()
    inv = archive.inventory()
    head = archive.load("head", inv)
    registry = read(old.OUT / "evaluation.json")["groups"]
    neg = packs["normal"]
    limits = indices(neg["values"], S["alpha"])
    initial = SCORES.index("initial")
    rows, decisions, differences = [], [], []
    for tag, data in packs.items():
        e, x = data["errors"], data["values"]
        for step in range(C["steps"] + 1):
            ef, ec = e[:, 0, step], e[:, 1, step]
            gap = ec - ef
            red = e[:, 0, 0] - ef
            ratio = gap / np.maximum(red, C["min_denominator"])
            rows.append(dict(group=tag, step=step, n=len(e), free=ef.mean(), constrained=ec.mean(),
                             mean_gap=gap.mean(), median_gap=np.median(gap),
                             q25=np.percentile(gap, 25), q75=np.percentile(gap, 75),
                             median_fraction=np.median(ratio),
                             median_free_improvement=np.median(red)))
        hit = x[:, 0] > limits[0]
        static = x[:, initial] > limits[initial]
        both = hit & static
        differences.append(dict(group=tag, n=len(x), median_gap=np.median(x[:, 0]),
                                median_constrained_cost=np.median(x[:, SCORES.index("relative")]),
                                median_initial=np.median(x[:, initial]),
                                correlation_initial=np.corrcoef(x[:, 0], x[:, initial])[0, 1],
                                correlation_pca=np.corrcoef(x[:, 0], x[:, SCORES.index("pca")])[0, 1],
                                both=int(both.sum()), only_gap=int(sum(hit & ~static)),
                                only_initial=int(sum(static & ~hit)), neither=int(sum(~hit & ~static)),
                                any_free_flip=int(data["free_flip"].any(1).sum()),
                                median_drop=np.median(data["free_drop"][:, -1])))
        if tag not in ["normal", "external", *DIRECT]:
            continue
        raw = select(tag, inv, head, registry)
        np.testing.assert_array_equal(raw["ids"], data["ids"])
        start, change, recovered = replay_free(net, par, raw, data)
        wrong = raw["label"] != raw["pred"]
        flip = data["free_flip"].any(1)
        decisions.append(dict(group=tag, n=len(data["ids"]), wrong=int(sum(wrong)),
                              reduced_gap=int(sum(change[wrong] > 0)),
                              median_original_lead=np.median(start[wrong]),
                              median_reduction=np.median(change[wrong]),
                              any_flip=int(sum(wrong & flip)), restored_at_end=int(sum(wrong & recovered)),
                              flagged_wrong=int(sum(hit & wrong)),
                              flagged_no_flip=int(sum(wrong & ~flip & hit))))
        print(decisions[-1])
    save("path.csv", rows)
    save("decision.csv", decisions)
    save("comparison.csv", differences)
    write(OUT / "diagnostics.json", dict(source=digest(OUT / "evaluation.json"),
          code=digest(HERE / "diagnose83.py"), files={k: digest(OUT / k) for k in
          ("path.csv", "decision.csv", "comparison.csv")}))


if __name__ == "__main__":
    main()
