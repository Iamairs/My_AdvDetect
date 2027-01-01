"""Lock all normal cuts before loading any evaluation features."""
import argparse
import time

from sparse92 import (P, OUT, np, check, read, write, digest, fitted, calibrate, load_scores,
                      flow, signature, score, checked_groups, FIELDS)


def calibrate_only():
    check(not (OUT/"lock.json").exists(), "existing calibration")
    nets, par, scenes = fitted()
    data, head, identities = flow.normal_sets()
    check(identities == scenes, "changed scenes")
    store = {}
    for tag in ("dev", "cal17"):
        rows = data[tag]
        names, values, nz = score(nets, par, rows[P["features"]], rows["deep"])
        print(tag, "median nonzero", np.median(nz), "median residual")
        for key in ("sparse", "linear"):
            js = [names.index("sparse_00")] + [names.index(f"{key}_{i:02}") for i in (1, 4, 8, 16)]
            print(key, np.round(np.median(values[:, js], axis=0), 4))
        store[tag] = values
    np.savez_compressed(OUT/"source.npz", **store)
    write(OUT/"lock.json", dict(code=signature(), methods=names, cuts=calibrate(store["cal17"]).tolist(),
          source=digest(OUT/"source.npz"), fit=digest(OUT/"fit.json")))


def evaluate():
    lock = read(OUT/"lock.json")
    check(lock["code"] == signature() and lock["fit"] == digest(OUT/"fit.json"), "training")
    check(lock["source"] == digest(OUT/"source.npz"), "calibration")
    with np.load(OUT/"source.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["cal17"]), lock["cuts"])
    nets, par, scenes = fitted()
    check(not (OUT/"evaluation.json").exists(), "evaluation complete")
    folder = OUT/"scores"
    folder.mkdir(exist_ok=True)
    history = {}
    for tag, row in checked_groups(scenes):
        start = time.perf_counter()
        names, table, nz = score(nets, par, row[P["features"]], row["deep"])
        check(names == lock["methods"], tag)
        elapsed = time.perf_counter()-start
        file = folder/(tag+".npz")
        np.savez_compressed(file, values=table, nonzero=nz, **{k: row[k] for k in FIELDS})
        history[tag] = dict(sha=digest(file), n=len(table), seconds=elapsed)
        print(tag, len(nz), "seconds", round(elapsed, 3))
    write(OUT/"evaluation.json", dict(lock=digest(OUT/"lock.json"), groups=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("calibrate", "evaluate", "report"))
    mode = parser.parse_args().step
    if mode == "report":
        from report91 import report
        report(OUT, P)
    else:
        (calibrate_only if mode == "calibrate" else evaluate)()
