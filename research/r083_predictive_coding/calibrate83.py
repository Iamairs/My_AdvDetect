"""Fix every threshold on held-out normal data before running the detector on test rows."""
import time

from common83 import (HERE, OUT, C, S, SOURCE, BRANCHES, digest, check, read, write, np,
                      normal_sets, signature, trained, calibrate)
from paths83 import score, SCORES


def frozen():
    net, par, _ = trained()
    lock = read(OUT / "lock.json")
    check(lock["code"] == signature("calibrate83.py", "paths83.py"), "changed program")
    check(lock["fit"] == digest(OUT / "fit.json") and lock["methods"] == SCORES, "fit or methods")
    check(lock["branches"] == BRANCHES and lock["source"] == digest(OUT / "source.npz"), "source")
    with np.load(OUT / "source.npz", allow_pickle=False) as a:
        cut = calibrate(a["cal17_values"])
    np.testing.assert_array_equal(cut, lock["cuts"])
    return net, par, cut


def main():
    if (OUT / "lock.json").exists():
        print("Checked", frozen()[2])
        return
    net, par, info = trained()
    sets, _, scenes = normal_sets()
    np.testing.assert_array_equal(scenes, par["source_scenes"])
    data, groups = {}, {}
    for key in ("dev", "cal17"):
        tic = time.perf_counter()
        arr, meta = score(net, par, sets[key])
        meta["seconds"] = time.perf_counter() - tic
        groups[key] = meta
        data.update({key + "_" + k: v for k, v in arr.items()})
        data[key + "_scene"] = sets[key]["scene"]
        print(key, meta, "mean error by step", arr["errors"].mean(0).round(7), flush=True)
        if key == "dev":
            np.testing.assert_allclose(arr["values"][:, SCORES.index("initial")].mean(),
                                       info["chosen"]["dev_mse"], rtol=1e-5)
            np.testing.assert_allclose(arr["values"][:, SCORES.index("ridge")].mean(),
                                       info["baseline_mse"]["ridge"])
    cuts = calibrate(data["cal17_values"])
    fp = (data["cal17_values"] > cuts).sum(0)
    print("source counts", fp, "cut", cuts, "dev counts", (data["dev_values"] > cuts).sum(0))
    check((fp <= S["alpha"] * S["cal17"]).all(), "calibration level")
    np.savez_compressed(OUT / "source.npz", **data)
    write(OUT / "lock.json", dict(code=signature("calibrate83.py", "paths83.py"), cuts=cuts.tolist(),
          methods=SCORES, branches=BRANCHES, fit=digest(OUT / "fit.json"), groups=groups,
          source=digest(OUT / "source.npz"), fp=fp.tolist(), steps=C["steps"]))
    frozen()


if __name__ == "__main__":
    main()
