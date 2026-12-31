"""Use the predeclared r082 cohorts. No optimization of inputs or model parameters."""
import time

from common83 import (HERE, OUT, C, P, S, archive, old, digest, read, write, check,
                      archived, torch, np)
from calibrate83 import frozen
from paths83 import score, SCORES

DEST = OUT / "scores"
FIELDS = ("ids", "label", "pred", "scene")
DIRECT = old.P["direct"]


def subset(pack, take):
    return {k: x[take] for k, x in pack.items()}


def reference(tag, registry):
    file = old.OUT / "scores" / (tag + ".npz")
    check(digest(file) == registry[tag]["scores"], tag)
    with np.load(file, allow_pickle=False) as a:
        return {k: a[k] for k in (*FIELDS, "values", "signed")}


def select(tag, inv, head, registry):
    rows = archived(tag, inv, head, evaluation=True)
    keep = rows["fold"] == S["fold"]
    if tag in P["controls"]:
        return subset(rows, keep)
    check(inv["groups"][tag]["sha256"] == registry[tag]["sha256"], tag)
    if tag in DIRECT:
        keep &= rows["success"].astype(bool)
    check(int(keep.sum()) == registry[tag]["available"], tag)
    rows = subset(rows, keep & ~np.isin(rows["ids"], registry[tag]["excluded"]))
    if tag in DIRECT:
        check(len(rows["ids"]) == archive.P["valid_counts"][DIRECT.index(tag)], tag)
    return rows


def transfer_inputs():
    # r082 bound the image tensor for each source, including its exact order.
    from evaluate82 import transfer_manifest, transfer
    from data058 import encode
    from base057 import INFO
    from advdetect.models.mstar import MstarResNet18
    d = old.reader()
    normal = d.clean("normal")
    manifest = transfer_manifest(d)
    location = old.ROOT / INFO["checkpoint"].replace(chr(92), "/")
    check(digest(location) == INFO["weight"], "transfer classifier")
    model = MstarResNet18(torch.load(location, weights_only=True, map_location="cpu"))
    model = model.requires_grad_(False).eval().to(C["transfer_device"])
    for source in old.P["sources"]:
        for tag in old.P["transfer_conditions"]:
            rows, _, _ = transfer(source, tag, d, normal, manifest)
            original = d.subset(source, tag)
            by_id = {k: j for j, k in enumerate(original["ids"])}
            images = d.cached(source, tag, normal)[[by_id[i] for i in rows["ids"]]]
            outputs = []
            for batch in torch.from_numpy(images).split(C["transfer_batch"]):
                outputs.append(encode(model, batch.to(C["transfer_device"])))
            new = {k: torch.cat([v[k] for v in outputs]).cpu().numpy() for k in ("deep", "signed", "c3", "z")}
            np.testing.assert_array_equal(new["z"].argmax(1), rows["pred"])
            np.testing.assert_allclose(new["signed"], rows["signed"], atol=C["transfer_max_abs_signed"])
            rows.update(new)
            yield source + "__" + tag, rows


def validate(tag, rows, base, registry, head, par):
    archive.validate(rows, head)
    ids = rows["ids"]
    check(len(np.unique(ids)) == len(ids) > 0 and np.all(rows["fold"] == S["fold"]), tag)
    check(not set(rows["scene"]).intersection(par["source_scenes"]), "scene leakage")
    if tag != "external":
        for field in ("label", "scene", "fold", "ids"):
            np.testing.assert_array_equal(rows[field], base[field][ids])
    if tag in ("normal", "external", *P["controls"]):
        check(len(ids) == S["external" if tag == "external" else "normal"], tag)
    else:
        check(np.all(rows["pred"] != rows["label"]) and
              np.all(base["pred"][ids] == rows["label"]), tag)
    if tag not in P["controls"]:
        ref = reference(tag, registry)
        for k in FIELDS:
            np.testing.assert_array_equal(rows[k], ref[k])
        diff = float(np.abs(rows["signed"] - ref["signed"]).max())
        check(diff <= (C["transfer_max_abs_signed"] if "__" in tag else 0), tag)
        return diff


def main():
    net, par, cuts = frozen()
    reg_path = old.OUT / "evaluation.json"
    check(digest(reg_path) == P["reference"], "r082 reference")
    registry = read(reg_path)["groups"]
    inv = archive.inventory()
    head = archive.load("head", inv)
    base = archived("normal", inv, head, evaluation=True)
    np.testing.assert_array_equal(base["ids"], np.arange(len(base["ids"])))
    test = base["fold"] == S["fold"]
    check(not set(base["scene"][test]) & set(base["scene"][~test]), "test scenes")
    DEST.mkdir(exist_ok=True, parents=True)
    groups = {}
    import sys
    sys.path.insert(0, str(HERE.parent / "r058_context_prediction"))

    def process(tag, rows):
        diff = validate(tag, rows, base, registry, head, par)
        start = time.perf_counter()
        data, meta = score(net, par, rows)
        meta.update(seconds=time.perf_counter() - start, delta_signed=diff)
        if tag in ("normal", "external", *DIRECT):
            ref = reference(tag, registry)
            np.testing.assert_allclose(data["values"][:, SCORES.index("md_signed")], ref["values"][:, -1],
                                       atol=1e-8, rtol=1e-8)
        file = DEST / (tag + ".npz")
        np.savez_compressed(file, **data, **{k: rows[k] for k in FIELDS})
        groups[tag] = dict(**meta, sha=digest(file), scenes=len(set(rows["scene"])))
        x = data["values"]
        print(tag, len(x), "median, cal hits", round(float(np.median(x[:, 0])), 7),
              int((x[:, 0] > cuts[0]).sum()), "increases", meta["increases"], flush=True)

    for tag in ("normal", "external", *P["controls"], *DIRECT):
        process(tag, select(tag, inv, head, registry))
    for tag, rows in transfer_inputs():
        process(tag, rows)
    check(set(groups) == set(registry).union(P["controls"]), "scope")
    write(OUT / "evaluation.json", dict(lock=digest(OUT / "lock.json"),
          code=digest(HERE / "evaluate83.py"), groups=groups, reference=P["reference"]))


if __name__ == "__main__":
    main()
