"""Calibration uses only normal data, separately from weight selection."""
from common84 import (HERE, OUT, T, TIMES, np, digest, read, write, check, signature, trained,
                      normal_sets, calibrate)
from score84 import score, SCORES


def frozen():
    nets, params, _ = trained()
    meta = read(OUT / "lock.json")
    check(meta["code"] == signature("score84.py", "calibrate84.py") and
          meta["methods"] == SCORES and meta["times"] == TIMES.tolist(), "protocol changed")
    check(meta["fit"] == digest(OUT / "fit.json") and meta["source"] == digest(OUT / "source.npz"),
          "calibration artifacts")
    with np.load(OUT / "source.npz", allow_pickle=False) as a:
        cuts = calibrate(a["cal17_values"])
        np.testing.assert_array_equal(cuts, meta["cuts"])
    return nets, params, cuts


def main():
    if (OUT / "lock.json").exists():
        print("Verified cuts", frozen()[2][:2])
        return
    nets, params, rec = trained()
    data, _, scenes = normal_sets()
    np.testing.assert_array_equal(scenes, params["source_scenes"])
    src = {}
    for tag in ("dev", "cal17"):
        values = score(nets, params, data[tag])
        for k, x in values.items():
            src[tag + "_" + k] = x
        src[tag + "_scene"] = data[tag]["scene"]
        print(tag, "MSE", values["mse"].mean(0), "cosine distance", values["cos"].mean(0),
              "linear", values["linear"].mean(0))
    for name in T["variants"]:
        v = src["dev_values"][:, SCORES.index(name)].mean()
        np.testing.assert_allclose(v, rec["chosen"][name]["mse"], rtol=2e-5)
    cuts = calibrate(src["cal17_values"])
    count = (src["cal17_values"] > cuts).sum(0)
    check((count == 19).all(), "ties at calibration cut")
    np.savez_compressed(OUT / "source.npz", **src)
    write(OUT / "lock.json", dict(code=signature("score84.py", "calibrate84.py"), methods=SCORES,
          times=TIMES.tolist(), cuts=cuts.tolist(), cal_hits=count.tolist(),
          source=digest(OUT / "source.npz"), fit=digest(OUT / "fit.json")))
    print("locked - dev score mean, cal cut, dev FP")
    for j, k in enumerate(SCORES):
        x = src["dev_values"][:, j]
        print(k, "%.8f" % x.mean(), "%.8f" % cuts[j], (x > cuts[j]).sum())
    frozen()


if __name__ == "__main__":
    main()
