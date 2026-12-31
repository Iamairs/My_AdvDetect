"""Check invariance to the common scale of a five-point error curve."""
import csv
import yaml
from scipy.linalg import helmert

from common85 import np, OUT, HERE, digest, check, write, read, S, indices, calibrate
from calibrate85 import frozen
from report85 import collect as primary, report

Q = yaml.safe_load((HERE/"shape.yaml").read_text(encoding="utf-8"))
DEST = OUT/Q["output"]
KEYS = Q["paths"]
NAMES = [k for path in KEYS for k in ("shape_"+path, "full_"+path, "ends_"+path, path)]


def writer(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def views(group):
    features = {}
    for key in KEYS:
        x = group[key]
        check(x.min() > 0, key)
        y = np.log(x)
        features["shape_"+key] = y @ helmert(y.shape[1]).T
        features["full_"+key] = y
        features["ends_"+key] = y[:, :1]-y[:, -1:]
    return features


def fit(group):
    par = {}
    for name, y in views(group).items():
        par[name+"_mean"] = y.mean(0)
        cov = np.atleast_2d(np.cov(y.T))
        check(np.linalg.eigvalsh(cov).min() > 0., name)
        par[name+"_precision"] = np.linalg.inv(cov)
    return par


def score(group, par):
    values = {}
    for name, y in views(group).items():
        z = y-par[name+"_mean"]
        values[name] = ((z@par[name+"_precision"])*z).sum(1)
    for k in KEYS:
        values[k] = group[k].mean(1)
    return np.column_stack([values[m] for m in NAMES])


def code():
    return {name:digest(HERE/name) for name in ("shape85.py","shape.yaml","report85.py")}


def locked():
    frozen()
    rec = read(DEST/"lock.json")
    check(rec["code"] == code() and rec["base"] == digest(OUT/"lock.json")
          and rec["params"] == digest(DEST/"shape.npz") and rec["methods"] == NAMES, "shape")
    with np.load(DEST/"shape.npz", allow_pickle=False) as f:
        par = dict(f)
    cuts = calibrate(par.pop("cal"))
    np.testing.assert_array_equal(cuts, rec["cuts"])
    return par, cuts


def prepare():
    if (DEST/"lock.json").exists():
        return locked()
    frozen()
    DEST.mkdir(exist_ok=True, parents=True)
    with np.load(OUT/"source.npz",allow_pickle=False) as f:
        par = fit({k:f["dev_"+k] for k in KEYS})
        data = {k:f["cal17_"+k] for k in KEYS}
        val = score(data,par)
    # Every shape score must be invariant under per-image positive rescaling.
    gain = np.geomspace(0.01,100.,len(val))[:,None]
    shifted = score({k:x*gain for k,x in data.items()},par)
    np.testing.assert_allclose(shifted[:,::4], val[:,::4], atol=1.e-10)
    cuts = calibrate(val)
    check(((val>cuts).sum(0)==19).all(), "tied cut")
    np.savez_compressed(DEST/"shape.npz",cal=val,**par)
    write(DEST/"lock.json", dict(code=code(), methods=NAMES, base=digest(OUT/"lock.json"),
          cuts=cuts.tolist(), params=digest(DEST/"shape.npz")))
    return locked()


def collect():
    par, cuts = locked()
    packs, _, _ = primary()
    for k,a in packs.items():
        a["values"] = score(a, par)
    return packs, cuts, indices(packs["normal"]["values"], S["alpha"])


def main():
    prepare()
    files = report(*collect(), NAMES, writer, Q)
    write(DEST/"report.json", dict(ref=digest(OUT/"evaluation.json"), lock=digest(DEST/"lock.json"),
          files={k:digest(DEST/k) for k in files}))


if __name__ == "__main__":
    main()
