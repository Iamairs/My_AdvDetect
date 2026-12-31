"""Use normal development errors for scale, separate calibration scenes for thresholds."""
from common87 import (OUT, base, trained, signature, digest, read, write, calibrate, np, check, P)
from score87 import paths, values, dev_units, SCORES, VARIANTS


def code():
    return signature("score87.py", "calibrate87.py")


def frozen():
    lock = read(OUT / "lock.json")
    nets, par, _ = trained()
    check(lock["code"] == code() and lock["methods"] == SCORES, "score lock")
    check(lock["fit"] == digest(OUT / "fit.json") and
          lock["source"] == digest(OUT / "source.npz"), "source lock")
    with np.load(OUT / "source.npz", allow_pickle=False) as src:
        units = {k[5:]: src[k] for k in src.files if k.startswith("unit_")}
        cuts = calibrate(src["cal17_values"])
    np.testing.assert_array_equal(cuts, lock["cuts"])
    return (nets, par, units), cuts


def main():
    if (OUT / "lock.json").exists():
        print("verified", frozen()[1][0])
        return
    nets, par, _ = trained()
    data, head, scenes = base.prev.normal_sets()
    np.testing.assert_array_equal(scenes, par["source_scenes"])
    for key in ("weight", "bias"):
        np.testing.assert_array_equal(head[key], par[key])
    src = {}
    for tag in ("dev", "cal17"):
        p = data[tag]
        raw = paths(nets, par, p["deep"])
        np.testing.assert_array_equal(raw["pred"], p["pred"])
        if tag == "dev":
            units = dev_units(raw)
            src.update({"unit_"+k: v for k, v in units.items()})
        raw["values"] = values(raw, par, units, p["deep"], p["signed"])
        src.update({tag+"_"+k: v for k, v in raw.items()})
        for k in ("scene", "label"):
            src[tag+"_"+k] = p[k]
        for v in VARIANTS:
            print(tag, v, "preserved", (raw[v+"_pred"] == raw["pred"][:, None]).sum(0),
                  "MSE", np.round(raw[v+"_feature"].mean(0), 6),
                  "gap RMS", np.round(np.sqrt((raw[v+"_delta"]**2).mean(0)), 4), flush=True)
    cuts = calibrate(src["cal17_values"])
    count = (src["cal17_values"] > cuts).sum(0)
    check((count == 19).all(), "calibration ties")
    np.savez_compressed(OUT / "source.npz", **src)
    write(OUT / "lock.json", dict(code=code(), methods=SCORES, cuts=cuts.tolist(), cal_hits=count.tolist(),
          fit=digest(OUT / "fit.json"), source=digest(OUT / "source.npz"), primary=P["primary"]))
    print("frozen", len(SCORES), frozen()[1][0])


if __name__ == "__main__":
    main()
