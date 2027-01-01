"""Cross-check frozen rows, the geometry of the two halves, and the test-only projection bound."""
from observe89 import P, HERE, PRIMARY, DEST, OUT, K, np, start, read, write, check, digest, binding, load
from analysis89 import pairs


def files():
    docs = {}
    for stem in ("observations", "report", "residual", "repeat", "control/record", "control/modes",
                 "control/sign", "control/signal"):
        path = DEST / (stem+".json")
        obj = read(path)
        docs[stem] = digest(path)
        for file, val in obj.get("code", obj.get("signature", {})).items():
            check(digest(HERE / file) == val, file)
        if stem == "report":
            check(obj["source"] == docs["observations"], "bindings")
        for key, val in obj.get("files", {}).items():
            if stem == "residual":
                f = DEST / key / "power.npz"
            elif stem == "observations":
                f = DEST / (key+".npz")
            else:
                f = path.parent / key
            check(digest(f) == (val["hash"] if isinstance(val, dict) else val), f)
        for field, file in {
            "control/record": {"csv":"control.csv"},
            "control/sign": {"table":"sign.csv"},
            "control/signal": {"output":"power.csv", "intervals":"sign_intervals.csv"},
            "control/modes": {"profiles":"structure.csv", "tables":"modes.csv"},
            "repeat": {"table":"repeat.csv"},
            "residual": {"energy":"test_energy.csv", "bounds":"residual.csv"},
        }.get(stem, {}).items():
            check(obj[field] == digest(DEST/file), file)
    folder = DEST / "mstar" / "controls"
    meta = read(folder/"noise.json")
    for key, sha in meta["code"].items():
        check(digest(HERE/key) == sha, key)
    check(meta["table"] == digest(DEST/"noise.csv"), "non-adversarial inputs")
    for key, sha in meta["files"].items():
        check(digest(folder/(key+".npz")) == sha, key)
    docs["noise"] = digest(folder/"noise.json")
    return docs


def verify_groups():
    rows = 0
    error = []
    for path in read(DEST / "observations.json")["files"]:
        ds, name, group = path.split("/")
        tag = "normal" if group == "normal" else P["conditions"][ds]
        if group != "transfer":
            orig, _ = load(OUT/ds/name, tag, binding(ds, name))
        else:
            loc = OUT / "fixed_source" / ds / name / (tag+".npz")
            check(digest(loc) == read(loc.with_suffix(".json"))["sha"], loc)
            with np.load(loc, allow_pickle=False) as f:
                orig = dict(f)
        with np.load(DEST / (path+".npz"), allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"], orig["ids"])
            np.testing.assert_array_equal(a["views"], orig["views"])
            rows += len(a["ids"])
            for j, k in enumerate(["main", "held"]):
                np.testing.assert_allclose(orig["values"][:, j], a[k], atol=1.e-8, rtol=2.e-5)
                error.append(np.max(np.abs(orig["values"][:, j]-a[k])))
            np.testing.assert_allclose(a["md_total"]-a["copy_var"]*((K-1)/K), a["held"],
                                       atol=2.e-7, rtol=1.e-4)
            np.testing.assert_allclose(a["half_cos"], a["cross"]/(2*np.sqrt(a["half_a"]*a["half_b"])),
                                       atol=1.e-6, rtol=1.e-5)
            for key in ("h", "pixels"):
                check((a[key+"_coherent"] <= 1.00001*a[key+"_total"]).all(), key)
    return rows, float(max(error))


def verify_controls():
    for ds in P["conditions"]:
        with np.load(DEST/ds/"power.npz") as a:
            np.testing.assert_allclose(a["min_relative_l2"]**2 + a["hh_fraction_change"], 1., atol=1.e-6)
            check(np.all(a["residual_of_average"] >= a["min_relative_l2"]-1.e-6), ds)
            check(np.all(a["residual"] >= a["residual_of_average"]-1.e-6), ds)
        packed = pairs(ds, PRIMARY)
        r = packed["direct"]
        if ds == "mstar":
            check((r["views"] == r["views"][:, :1]).all(), "original error retained")
        for name in [PRIMARY] + ([P["comparator"]] if ds == "mstar" else []):
            stem = DEST / "control" / (ds+"_"+name)
            with np.load(stem.with_suffix(".npz")) as a, np.load(str(stem)+"_sign.npz") as b:
                np.testing.assert_array_equal(a["ids"], b["ids"])
                for key in P["control"]["directions"]:
                    np.testing.assert_allclose(a[key+"_pixels"], b[key+"_pixels"], rtol=2.e-6, atol=1.e-9)


if __name__ == "__main__":
    start()
    ids = files()
    rows, err = verify_groups()
    verify_controls()
    print("verified", rows, "observations; max abs score difference", err)
    write(DEST / "audit.json", dict(code=digest(HERE/"audit89.py"), manifests=ids, n=rows, max_abs=err))
