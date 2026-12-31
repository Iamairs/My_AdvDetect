"""One final consistency check over all locks, inherited comparators and report tables."""
import yaml

from common87 import (OUT, HERE, base, np, read, write, digest, check, save)
from report87 import collect
from checks87 import FIELDS
from local87 import local as reference_module
from report86 import collect as reference86
from audit85 import verify


def audit(root, reference, local):
    # Compare all stored hashes, also for scripts not used by a particular report.
    result = {}
    prior = read(reference_module.OUT / "evaluation.json")["groups"]
    for sub in ("", "holdout", "local", "within", "sampler", "amplitude"):
        folder = root / sub
        lock = read(folder / "lock.json")
        meta = read(folder / "evaluation.json")
        names = lock["methods"]
        if sub:
            check(meta["link"]["lock"] == digest(folder / "lock.json"), sub)
            cfg = yaml.safe_load((HERE / (sub+".yaml")).read_text(encoding="utf-8"))
            check(cfg["output"] == sub and cfg["primary"] in names, sub)
            for k in ("checks87.py", sub+"87.py", sub+".yaml"):
                fit = read(folder/"fit.json") if (folder/"fit.json").exists() else lock
                check(digest(HERE / k) in str(fit), k)
        inputs = {}
        for tag, rec in meta["groups"].items():
            path = folder / "scores" / (tag+".npz")
            check(digest(path) == rec["sha"], tag)
            with np.load(path, allow_pickle=False) as f:
                inputs[tag] = {k: f[k] for k in (*FIELDS, "values")}
                for k in FIELDS:
                    np.testing.assert_array_equal(f[k], reference[tag][k])
                if "views" in f:
                    np.testing.assert_array_equal(f["views"], local[tag]["views"])
                if "pixels" in rec:
                    check(rec["pixels"] == prior[tag]["pixels"], tag)
        line = np.asarray(lock["cuts"])
        limits = base.indices(inputs["normal"]["values"], base.S["alpha"])
        src = "cal17.npz" if sub else "source.npz"
        check(digest(folder / src) == lock["cal" if sub else "source"], src)
        with np.load(folder / src, allow_pickle=False) as f:
            result[sub or "main"] = verify(folder, names, inputs, line, limits, f["values" if sub else "cal17_values"])
        check(result[sub or "main"]["report"] == read(folder / "audit.json")["report"], sub)
        print(sub or "main", result[sub or "main"]["metrics"], "verified", flush=True)
    return result


def sampler_checks(packs):
    rows = []
    for key, ref in packs.items():
        with np.load(OUT / "sampler/scores" / (key+".npz"), allow_pickle=False) as x, np.load(
                OUT / "amplitude/scores" / (key+".npz"), allow_pickle=False) as y:
            np.testing.assert_array_equal(x["values"], y["values"][:, :3])
            for name, v, rms in [("conditional", ref["views"], ref["image_rms"]),
                                 ("histogram", x["histogram_views"], x["rms"][:, 0]),
                                 ("uniform", x["uniform_views"], x["rms"][:, 1]),
                                 ("histogram_matched", y["matched_views"], y["rms"])]:
                np.testing.assert_array_equal(v[:, 0], x["pred"])
                rows.append(dict(group=key, method=name, n=len(v), median_rms_255=np.median(rms)*255,
                                 changed=(v[:, 1:] != v[:, :1]).any(1).sum()))
    save("sampler_comparison.csv", rows)


def main():
    reference = collect()[0]
    local = reference86()[0]
    results = audit(OUT, reference, local)
    sampler_checks(local)
    diagnostic = read(OUT / "compact/diagnostics.json")
    check(diagnostic["replay"] == digest(OUT / "compact/replay.json"), "replay")
    for path, sha in diagnostic["files"].items():
        check(digest(OUT / "compact" / path) == sha, path)
    write(OUT / "verified.json", dict(checks=results, code=digest(HERE / "verify87.py"),
          explanation=digest(OUT / "compact/diagnostics.json"), sampler=digest(OUT / "sampler_comparison.csv")))
    print("metrics", sum(r["metrics"] for r in results.values()))


if __name__ == "__main__":
    main()
