"""Dev estimates error scales. Only cal17 sets the operating thresholds."""
from common85 import (np, P, OUT, base, previous, trained, signature, read, write, check, digest, calibrate)
from score85 import score, scales, SCORES, NORM_KEYS
from score84 import SCORES as PREV


def frozen():
    info = read(OUT/"lock.json")
    nets, par, _ = trained()
    check(info["code"] == signature("score85.py","calibrate85.py") and info["methods"] == SCORES,
          "changed score")
    check(info["fit"] == digest(OUT/"fit.json") and info["source"] == digest(OUT/"source.npz"), "fit lock")
    with np.load(OUT/"source.npz", allow_pickle=False) as src:
        variances = {k:src["var_"+k] for k in NORM_KEYS}
        cuts = calibrate(src["cal17_values"])
    np.testing.assert_array_equal(cuts, info["cuts"])
    return (nets, par, previous()[:2], variances), cuts


def crosscheck(current, baseline):
    for m in ("flow", "cosine", "regression", "md_signed"):
        np.testing.assert_allclose(current[:, SCORES.index(m)], baseline[:, PREV.index(m)],
                                   rtol=1.e-9, atol=1.e-12)


def main():
    if (OUT/"lock.json").exists():
        print("verified", frozen()[1])
        return
    nets, par, _ = trained()
    prior = previous()[:2]
    data, _, scenes = base.normal_sets()
    np.testing.assert_array_equal(scenes, par["source_scenes"])
    var = scales(nets, par, prior, data["dev"])
    src = {"var_"+k:x for k,x in var.items()}
    with np.load(base.OUT/"source.npz", allow_pickle=False) as prev:
        for tag in ("dev", "cal17"):
            group = data[tag]
            out = score(nets, par, prior, var, group)
            crosscheck(out["values"], prev[tag+"_values"])
            np.testing.assert_array_equal(out.pop("pred_check"), group["pred"])
            src.update({tag+"_"+k:x for k,x in out.items()})
            src[tag+"_scene"] = group["scene"]
            src[tag+"_label"] = group["label"]
    cuts = calibrate(src["cal17_values"])
    nfp = (src["cal17_values"]>cuts).sum(0)
    check((nfp==19).all(), "calibration ties")
    for j, m in enumerate(SCORES):
        print(m, "dev and cal medians",
              np.round([np.median(src[t+"_values"][:,j]) for t in ("dev", "cal17")],6),
              "cut", round(cuts[j],6))
    np.savez_compressed(OUT/"source.npz", **src)
    write(OUT/"lock.json", dict(code=signature("score85.py","calibrate85.py"), methods=SCORES,
          cuts=cuts.tolist(), cal_hits=nfp.tolist(), source=digest(OUT/"source.npz"),
          fit=digest(OUT/"fit.json"), primary=P["primary"]))
    frozen()


if __name__ == "__main__":
    main()
