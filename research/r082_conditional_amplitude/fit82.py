"""Fit and lock the shared regression before opening the evaluation images."""
import sys
import shutil

from model82 import (HERE, P, S, OUT, check, signature, archive, write, digest, reader,
                     np, pack_pixels, fit, score, calibrate, locked)


def main():
    if (OUT / "lock.json").exists():
        print("Verified existing fit", locked()["cut"])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    check(P["direct"] == archive.P["direct"] and S["fold"] == archive.P["fold"], "scope")
    check(P["model"] == archive.P["model"] and S["alpha"] == archive.P["alpha"], "settings")
    inv, data = archive.inventory(), reader()
    head = archive.load("head", inv)
    scenes, result, meta = set(), {}, {}
    for tag in ("fit", "dev", "cal17"):
        rows = archive.load(tag, inv)
        archive.validate(rows, head)
        np.testing.assert_array_equal(rows["label"], data.labels(tag))
        np.testing.assert_array_equal(rows["scene"], [r["parent_scene"] for r in data.records()[tag]])
        check(len(rows["label"]) == S[tag] and not (set(rows["scene"]) & scenes), tag)
        scenes.update(rows["scene"])
        b = pack_pixels(tag, data.clean(tag), rows, inv)
        if tag == "fit":
            par = fit(b, rows)
        x = score(b, rows, par)
        result[tag] = x
        meta[tag] = dict(n=len(x), scenes=len(set(rows["scene"])),
                         images=inv["groups"][tag]["pixels"],
                         features=inv["groups"][tag]["sha256"])
        print(tag, meta[tag]["n"], "median", np.median(x, axis=0), flush=True)
    par["cut"] = calibrate(result["cal17"])
    np.testing.assert_allclose(par["scale"], 4.253134559757489, rtol=1e-9)
    np.testing.assert_allclose(par["cut"][0], -0.009424002966417058, atol=1e-9)
    np.testing.assert_array_equal((result["dev"] > par["cut"]).sum(0)[:3], [22, 18, 18])
    np.testing.assert_array_equal((result["cal17"] > par["cut"]).sum(0), [19]*4)
    result["source_scenes"] = np.array(sorted(scenes))
    np.savez_compressed(OUT / "predictor.npz", **par)
    np.savez_compressed(OUT / "source_scores.npz", **result)
    shutil.copyfile(HERE / "protocol.yaml", OUT / "protocol.yaml")
    paths = ("predictor.npz", "source_scores.npz", "protocol.yaml")
    write(OUT / "lock.json", dict(code=signature(), scores=P["scores"], cuts=par["cut"].tolist(),
          groups=meta, zero=P["zero_cut"], data=archive.P["manifest_sha"], base=P["base"],
          model=archive.P["weight_sha"], numpy=np.__version__, python=sys.version,
          files={p:digest(OUT / p) for p in paths}))
    print("Locked", locked()["cut"])


if __name__ == "__main__":
    main()
