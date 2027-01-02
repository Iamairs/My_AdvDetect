"""Check nuisance specificity, including previously unseen smooth random fields."""
from range102 import (R, HERE, OUT, P, Source, base, check, compute, digest, hash_array,
                      load, noisy, np, read, scores, setup, signature, write)
from depend102 import combine, Detector, get, TARGET, validate
from report102 import packs, save, key_info
from report88 import auc


def smooth(src, dep, state):
    ds = src.ds
    folder = OUT/ds/"range"
    path = folder/"smooth.npz"
    x, info = src.images("normal")
    y = noisy(x, "smooth", np.random.default_rng(R["seed"]+1))
    key = dict(code=digest(HERE/"range_replay102.py"), lock=digest(folder/"lock.json"),
               pixels=hash_array(y))
    meta = folder/"smooth.json"
    if not meta.exists():
        sampler, sha = get(src)
        validate(src, TARGET, sha)
        detector = Detector(src, TARGET, sampler)
        detector.restore(base.OUT/ds/TARGET)
        check(detector.names[0] == "within_md", "score order")
        m = detector.run(y)["values"][:, 0]
        raw = compute(src, state, y, m)
        _, v = combine(raw, dep["median"], dep["scale"])
        np.savez_compressed(path, ids=info["ids"], values=v)
        write(meta, dict(binding=key, sha=digest(path)))
    check(read(meta) == dict(binding=key, sha=digest(path)), "smooth")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["ids"], info["ids"])
        return f["values"]


def evaluate(ds):
    src = Source(ds)
    spec = read(OUT/ds/"range"/"lock.json")
    check(signature(ds) == spec["signature"], "range lock")
    dep, state = load(src)
    with np.load(OUT/ds/"depend"/"cal.npz") as f:
        c = scores(f["values"], dep, spec["limits"])
        np.testing.assert_array_equal(spec["cuts"], base.cuts(c, True))
    names, _, blocks = packs(ds)
    raw = {k: b["values"][:, [names.index(j) for j in dep["names"]]] for k, b in blocks.items()}
    raw["control__smooth"] = smooth(src, dep, state)
    vals = {k: np.column_stack([v, scores(v, dep, spec["limits"])]) for k, v in raw.items()}
    labels = dep["names"] + spec["names"]
    fixed = np.array(dep["cuts"]+spec["cuts"])
    ctrls, rows = [], []
    for key, v in vals.items():
        if key not in ("normal", "external") and not key.startswith("control__"):
            continue
        cut = base.cuts(v)
        for i, m in enumerate(labels):
            ctrls.append(dict(dataset=ds, negative=key, method=m, n=len(v), fixed=fixed[i],
                              fpr=(v[:, i] > fixed[i]).mean(), q50=np.median(v[:, i]),
                              q95=cut[i]))
        for g, y in vals.items():
            s, t = key_info(g)
            if s == "control" or t in ("normal", "external"):
                continue
            for i, m in enumerate(labels):
                rows.append(dict(dataset=ds, negative=key, source=s, attack=t, method=m,
                             n=len(y), auroc=auc(v[:, i], y[:, i]), tpr5=(y[:, i] > cut[i]).mean(),
                             fixed_tpr=(y[:, i] > fixed[i]).mean(), fixed_fpr=(v[:, i] > fixed[i]).mean()))
        print(ds, key, "FP", np.round(100*(v > fixed).mean(0), 2), flush=True)
    return rows, ctrls


if __name__ == "__main__":
    setup()
    for dataset in P["datasets"]:
        check(read(OUT/dataset/"range"/"lock.json")["signature"] == signature(dataset), "frozen")
    results, controls = [], []
    for dataset in P["datasets"]:
        a, b = evaluate(dataset)
        results.extend(a)
        controls.extend(b)
    save("specificity.csv", results)
    save("range_controls.csv", controls)
