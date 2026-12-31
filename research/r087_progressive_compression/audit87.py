"""Recompute per-image contrasts, a single-image path and empirical ROC results independently."""
from common87 import (np, torch, base, OUT, HERE, DIMS, read, digest, write, check, coordinates)
from report87 import collect, SCORES
from calibrate87 import frozen
from audit85 import verify


def check_scores(raw, units):
    n = len(raw["pred"])
    y = raw["pred"]
    z = raw["z"]
    np.testing.assert_array_equal(z.argmax(1), y)
    np.testing.assert_allclose(np.diff(np.sort(z, axis=1)[:, -2:]).ravel(), raw["gap"])
    for k in ("ordered", "pca"):
        steps = raw[k+"_z"]
        np.testing.assert_array_equal(steps.argmax(-1), raw[k+"_pred"])
        logits = steps - z[:, None, :]
        error = logits.var(axis=-1)
        np.testing.assert_allclose(error, raw[k+"_logits"], atol=1.e-13)
        gap = np.empty((n, len(DIMS)))
        for label in range(z.shape[1]):
            idx = y == label
            x = steps[idx]
            gap[idx] = x[:, :, label] - np.delete(x, label, axis=-1).max(-1)
        diff = raw["gap"][:, None] - gap
        np.testing.assert_allclose(diff, raw[k+"_delta"], atol=1.e-13)
        for field, arr in (("gap", diff**2), ("logits", error), ("feature", raw[k+"_feature"])):
            name = k+"_"+field
            np.testing.assert_allclose((arr / units[name]).mean(1), raw["values"][:, SCORES.index(name)],
                                       rtol=1e-10, atol=1e-11)
        same = (steps.argmax(2) == y[:, None])
        np.testing.assert_array_equal(same, gap > 0)


def direct_decode(args, src):
    (nets, par, _) = args
    data, head, _ = base.prev.normal_sets()
    for name in ("dev", "cal17"):
        x = data[name]["deep"]
        rows = np.arange(len(x))[::37]
        for i in rows:
            u = torch.from_numpy(coordinates(x[i], par))
            encoded = nets["ordered"].encoder(u)
            for j, d in enumerate(DIMS):
                # Decode a literal slice with a shortened first projection, not a masked batch.
                decoder = nets["ordered"].decoder
                h = decoder[0].weight[:, :d] @ encoded[:d] + decoder[0].bias
                v = decoder[2](torch.nn.functional.silu(h)).numpy()
                rec = v * par["scale"] + par["center"]
                z = head["weight"] @ rec + head["bias"]
                np.testing.assert_allclose(z, src[name+"_ordered_z"][i, j], atol=2.e-12)
                err = np.mean(((rec-x[i])/par["scale"])**2)
                np.testing.assert_allclose(err, src[name+"_ordered_feature"][i, j], atol=2.e-12)


def main():
    args, thresholds = frozen()
    packs, cuts, limits = collect()
    np.testing.assert_array_equal(thresholds, cuts)
    report = read(OUT / "report.json")
    check(report["code"] == digest(HERE / "report87.py") and
          report["evaluation"] == digest(OUT / "evaluation.json"), "report registry")
    for raw in packs.values():
        check_scores(raw, args[2])
    with np.load(OUT / "source.npz", allow_pickle=False) as f:
        src = dict(f)
    for k in ("cal17", "dev"):
        check_scores({s[len(k)+1:]: v for s, v in src.items() if s.startswith(k+"_")}, args[2])
    direct_decode(args, src)
    audit = verify(OUT, SCORES, packs, cuts, limits, src["cal17_values"])
    check(audit["groups"] == 26 and audit["n"] == 13237, "scope")
    write(OUT / "audit.json", dict(**audit, code=digest(HERE / "audit87.py")))
    print(audit)


if __name__ == "__main__":
    main()
