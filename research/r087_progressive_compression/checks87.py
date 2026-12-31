"""Common locks, archives and independent metric verification for follow-up controls."""
from common87 import HERE, OUT, S, digest, read, write, np, check, calibrate, indices, save
from report85 import report
from audit85 import verify

FIELDS = ("ids", "scene", "label", "pred")


def bind(*scripts):
    return dict(primary=digest(OUT / "lock.json"), code={k: digest(HERE/k) for k in ("checks87.py", *scripts)})


def lock(folder, identity, names, **cal):
    folder.mkdir(exist_ok=True)
    path = folder / "cal17.npz"
    file = folder / "lock.json"
    if file.exists():
        expected = read(file)
        check(identity == expected["identity"] and expected["methods"] == names and
              digest(path) == expected["cal"], "score identity")
        with np.load(path, allow_pickle=False) as f:
            t = calibrate(f["values"])
        np.testing.assert_array_equal(t, expected["cuts"])
        return t
    cuts = calibrate(cal["values"])
    check(len(cal["values"]) == S["cal17"] and ((cal["values"] > cuts).sum(0) == 19).all(), "cal17")
    np.savez_compressed(path, **cal)
    write(file, dict(identity=identity, methods=names, cuts=cuts.tolist(), cal=digest(path)))
    return lock(folder, identity, names)


def store_group(folder, x, rows, tag, binding, **info):
    file = folder / "scores" / (tag+".npz")
    check(np.isfinite(x["values"]).all() and len(x["values"]) == len(rows["ids"]), tag)
    np.savez_compressed(file, **x, **{k: rows[k] for k in FIELDS})
    record = dict(n=len(rows["ids"]), sha=digest(file), link=binding, **info)
    write(file.with_suffix(".json"), record)
    return record


def restore(folder, link):
    meta = read(folder / "evaluation.json")
    check(meta["link"] == link, "evaluation identity")
    data = {}
    for tag, item in meta["groups"].items():
        file = folder / "scores" / (tag+".npz")
        check(item["link"] == link and item["sha"] == digest(file) and
              read(file.with_suffix(".json")) == item, tag)
        with np.load(file, allow_pickle=False) as f:
            data[tag] = dict(f)
        check(len(data[tag]["ids"]) == item["n"], tag)
    return data


def summarize(folder, names, cfg, cuts, link, validate):
    packs = restore(folder, link)
    limits = indices(packs["normal"]["values"], S["alpha"])
    with np.load(folder / "cal17.npz", allow_pickle=False) as f:
        cal = dict(f)
    for group in [cal, *packs.values()]:
        validate(group)
    files = report(packs, cuts, limits, names, lambda k, r: save(folder / k, r), cfg)
    write(folder / "report.json", dict(source=digest(folder / "evaluation.json"),
          files={k: digest(folder/k) for k in files}))
    result = verify(folder, names, packs, cuts, limits, cal["values"])
    check(result["groups"] == 26 and result["n"] == 13237, "scope")
    write(folder / "audit.json", result)
    print(result)
