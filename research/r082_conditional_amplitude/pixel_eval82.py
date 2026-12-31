"""The learned model sees the same untransformed frozen features and blocks as the linear test."""
from model82 import (HERE, OUT, np, check, read, write, digest, indices, S)
from pixel82 import (DEV, C, DEST, Cooler, setup, prepare, predict, frozen, torch)


def main():
    setup()
    net, par, rms, cuts = frozen()
    verified = read(OUT/"evaluation.json")
    check(verified["lock"] == digest(OUT/"lock.json") and
          verified["code"] == digest(HERE/"evaluate82.py"), "linear evaluation")
    cool, tables = Cooler(), {}
    for key, meta in verified["groups"].items():
        file = OUT/"scores"/(key+".npz")
        check(digest(file) == meta["scores"], key)
        with np.load(file, allow_pickle=False) as r:
            group, _ = prepare(r["blocks"], r["signed"], par, rms)
            tables[key+"_ids"] = r["ids"]
        x = predict(net, group, cool)
        tables[key] = x
        if key == "normal":
            test = indices(x, S["alpha"])
        print(key, len(x), "median", round(np.median(x[:,0]),6),
              "cal", int(sum(x[:,0] > cuts[0])), "zero", int(sum(x[:,0] > 0)),
              "ROC", (x > test).sum(0), flush=True)
    np.savez_compressed(DEST/"scores.npz", **tables)
    write(DEST/"evaluation.json", dict(lock=digest(DEST/"lock.json"),
          linear=digest(OUT/"evaluation.json"), code=digest(HERE/"pixel_eval82.py"),
          scores=digest(DEST/"scores.npz"), conditions=list(verified["groups"]),
          peak=cool.peak, cooling=cool.paused, torch=str(torch.__version__), device=DEV))


if __name__ == "__main__":
    main()
