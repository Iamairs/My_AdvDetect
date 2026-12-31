"""Only called after score, parameters and source thresholds have been frozen."""
import time
from common85 import (base, np, OUT, HERE, digest, check, read, write, S, P)
from calibrate85 import frozen, crosscheck
from score85 import score, SCORES
from evaluate84 import transferred
from evaluate83 import FIELDS, DIRECT, select, validate
from report84 import collect as prior_scores


def main():
    args, cuts = frozen()
    original, _, _ = prior_scores()
    out = OUT / "scores"
    out.mkdir(exist_ok=True, parents=True)
    groups = {}
    inv = base.archive.inventory()
    head = base.archive.load("head", inv)
    old = base.old.OUT / "evaluation.json"
    check(digest(old) == base.prev.P["reference"], "cohort binding")
    ref = read(old)["groups"]
    normal = base.prev.archived("normal", inv, head, evaluation=True)
    np.testing.assert_array_equal(normal["ids"], np.arange(len(normal["ids"])))
    fold = normal["fold"] == S["fold"]
    check(not set(normal["scene"][fold]).intersection(normal["scene"][~fold]), "scene overlap")

    def process(tag, rows):
        delta = validate(tag, rows, normal, ref, head, args[1])
        for name in FIELDS:
            np.testing.assert_array_equal(original[tag][name], rows[name])
        start = time.perf_counter()
        data = score(*args, {k:rows[k] for k in ("early","deep","signed")})
        elapsed = time.perf_counter()-start
        np.testing.assert_array_equal(rows["pred"], data.pop("pred_check"))
        crosscheck(data["values"], original[tag]["values"])
        path = out / (tag+".npz")
        np.savez_compressed(path, **data, **{k: rows[k] for k in FIELDS})
        groups[tag] = dict(n=len(rows["ids"]), scenes=len(set(rows["scene"])), sha=digest(path),
                           delta_signed=delta, seconds=elapsed)
        hits = (data["values"]>cuts).sum(0)
        print(tag, len(rows["ids"]), "fixed detections",
              {k:int(hits[SCORES.index(k)]) for k in P["primary"]+["relative","gaussian"]}, flush=True)

    for tag in ("normal", "external", *base.CONTROLS, *DIRECT):
        rows = select(tag, inv, head, ref)
        rows["early"] = base.early(tag, inv, rows["ids"])
        process(tag, rows)
    for tag, rows in transferred():
        process(tag, rows)
    check(set(groups) == set(original), "missing groups")
    write(OUT/"evaluation.json", dict(lock=digest(OUT/"lock.json"), groups=groups,
          reference=digest(base.OUT/"evaluation.json"), code=digest(HERE/"evaluate85.py")))


if __name__ == "__main__":
    main()
