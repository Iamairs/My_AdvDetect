"""Only evaluate after the normal-only fit and score lock. Reuse r084 cohorts unchanged."""
import time

from common87 import (base, np, OUT, HERE, S, digest, read, write, check)
from calibrate87 import frozen
from score87 import score, SCORES
from evaluate84 import transferred
from evaluate83 import FIELDS, DIRECT, select, validate
from report84 import collect as previous, SCORES as PREV


def main():
    args, cuts = frozen()
    old, _, _ = previous()
    out = OUT / "scores"
    out.mkdir(exist_ok=True, parents=True)
    groups = {}
    inv = base.archive.inventory()
    head = base.archive.load("head", inv)
    path = base.old.OUT / "evaluation.json"
    check(digest(path) == base.prev.P["reference"], "reference")
    registry = read(path)["groups"]
    normal = base.prev.archived("normal", inv, head, evaluation=True)
    np.testing.assert_array_equal(normal["ids"], np.arange(len(normal["ids"])))
    fold = normal["fold"] == S["fold"]
    check(not set(normal["scene"][fold]).intersection(normal["scene"][~fold]), "scene overlap")

    def process(tag, rows):
        delta = validate(tag, rows, normal, registry, head, args[1])
        for field in FIELDS:
            np.testing.assert_array_equal(old[tag][field], rows[field])
        start = time.perf_counter()
        data = score(*args, rows["deep"], rows["signed"])
        elapsed = time.perf_counter() - start
        np.testing.assert_array_equal(rows["pred"], data.pop("pred"))
        for key in ("md_signed", "md_deep", "margin"):
            np.testing.assert_allclose(data["values"][:, SCORES.index(key)],
                                       old[tag]["values"][:, PREV.index(key)], atol=1e-9, rtol=1e-9)
        file = out / (tag+".npz")
        np.savez_compressed(file, **data, **{k: rows[k] for k in FIELDS})
        groups[tag] = dict(n=len(rows["ids"]), scenes=len(set(rows["scene"])), sha=digest(file),
                           seconds=elapsed, delta_signed=delta)
        consistent = data["ordered_pred"] == rows["pred"][:, None]
        print(tag, len(data["values"]), "preserved", consistent[:, 0].sum(), consistent.all(1).sum(),
              "fixed hits", int((data["values"][:, 0] > cuts[0]).sum()), flush=True)

    for tag in ("normal", "external", *base.CONTROLS, *DIRECT):
        process(tag, select(tag, inv, head, registry))
    for tag, rows in transferred():
        process(tag, rows)
    check(set(groups) == set(old), "scope")
    write(OUT / "evaluation.json", dict(lock=digest(OUT / "lock.json"), groups=groups,
          reference=digest(base.OUT / "evaluation.json"), code=digest(HERE / "evaluate87.py")))


if __name__ == "__main__":
    main()
