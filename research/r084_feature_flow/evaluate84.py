"""One pass over the same archived MSTAR cohorts as the preceding pilot."""
import time

from common84 import (HERE, ROOT, OUT, C, P, S, CONTROLS, prev, archive, old, early, np, torch,
                      check, digest, read, write)
from calibrate84 import frozen
from score84 import score, SCORES
from evaluate83 import FIELDS, DIRECT, reference, select, validate

DEST = OUT / "scores"


def transferred():
    from evaluate82 import transfer_manifest, transfer
    from data058 import encode
    from base057 import INFO
    from advdetect.models.mstar import MstarResNet18
    d = old.reader()
    normal = d.clean("normal")
    manifest = transfer_manifest(d)
    weight = ROOT / INFO["checkpoint"].replace(chr(92), "/")
    check(digest(weight) == INFO["weight"], "classifier")
    model = MstarResNet18(torch.load(weight, map_location="cpu", weights_only=True))
    device = C["transfer_device"]
    model = model.eval().requires_grad_(False).to(device)
    for source in old.P["sources"]:
        for tag in old.P["transfer_conditions"]:
            # Validate source and receiving predictions, pixel hashes and order using r082.
            meta, block_means, _ = transfer(source, tag, d, normal, manifest)
            src = d.subset(source, tag)
            pos = {v: i for i, v in enumerate(src["ids"])}
            x = d.cached(source, tag, normal)[[pos[v] for v in meta["ids"]]]
            np.testing.assert_allclose(old.blocks(x), block_means, atol=2.e-7)
            features = [encode(model, xx.to(device)) for xx in torch.from_numpy(x).split(C["transfer_batch"])]
            rec = {k: torch.cat([a[k] for a in features]).cpu().numpy() for k in ("early", "deep", "signed", "z")}
            np.testing.assert_array_equal(rec["z"].argmax(1), meta["pred"])
            np.testing.assert_allclose(rec["signed"], meta["signed"], atol=C["transfer_max_abs_signed"])
            yield source + "__" + tag, {**meta, **rec}


def main():
    nets, params, cuts = frozen()
    ref_path = old.OUT / "evaluation.json"
    check(digest(ref_path) == prev.P["reference"], "r082 cohort")
    ref = read(ref_path)["groups"]
    inv = archive.inventory()
    head = archive.load("head", inv)
    base = prev.archived("normal", inv, head, evaluation=True)
    np.testing.assert_array_equal(base["ids"], np.arange(len(base["ids"])))
    fold = base["fold"] == S["fold"]
    check(not set(base["scene"][fold]).intersection(base["scene"][~fold]), "overlap")
    groups = {}
    DEST.mkdir(exist_ok=True, parents=True)

    def process(tag, a):
        delta = validate(tag, a, base, ref, head, params)
        start = time.perf_counter()
        diag = score(nets, params, a)
        elapsed = time.perf_counter() - start
        table = diag["values"]
        if tag in ("normal", "external", *DIRECT):
            check(delta == 0., tag)
            np.testing.assert_allclose(table[:, SCORES.index("md_signed")],
                                       reference(tag, ref)["values"][:, -1], rtol=1e-8, atol=1e-8)
        file = DEST / (tag+".npz")
        np.savez_compressed(file, **diag, **{k: a[k] for k in FIELDS})
        groups[tag] = dict(n=len(table), scenes=len(set(a["scene"])), seconds=elapsed,
                           max_signed_error=delta, sha=digest(file))
        print(tag, len(table), "flow/cosine median", np.round(np.median(table[:, :2], 0), 6),
              "cal hits", (table[:, :2] > cuts[:2]).sum(0), flush=True)

    for tag in ("normal", "external", *CONTROLS, *DIRECT):
        data = select(tag, inv, head, ref)
        data["early"] = early(tag, inv, data["ids"])
        process(tag, data)
    for tag, data in transferred():
        process(tag, data)
    check(set(groups) == set(ref).union(CONTROLS), "scope")
    write(OUT / "evaluation.json", dict(fit_lock=digest(OUT / "lock.json"), groups=groups,
          code=digest(HERE / "evaluate84.py"), reference=prev.P["reference"]))


if __name__ == "__main__":
    main()
