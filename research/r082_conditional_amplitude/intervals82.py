"""Paired parent-scene bootstrap with a fresh empirical ROC threshold per resample."""
from model82 import np, P, S, HERE, OUT, digest, write, check
from report82 import collect, panels, summary_groups, save


def resample(packs, repeat, seed):
    scene, inverse = np.unique(packs["normal"]["scene"], return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(
        len(scene), np.ones(len(scene))/len(scene), size=repeat)
    weights = {key:counts[:, np.searchsorted(scene, pack["scene"])]
               for key, pack in packs.items() if key!="external"}
    for key in weights:
        check(np.isin(packs[key]["scene"], scene).all(), key)
    return weights


def estimates(packs, weights, j):
    normal = packs["normal"]["values"][:,j]
    order = np.argsort(normal)
    w = weights["normal"][:,order]
    n = w.sum(1)
    rank = n-np.floor(n*S["alpha"]).astype(int)
    cumulative = np.cumsum(w, axis=1)
    pos = (cumulative < rank[:,None]).sum(1)
    cut = normal[order[pos]]
    result = {}
    for src, tag, key in panels():
        val = packs[key]["values"][:,j]
        mass = weights[key]
        denom = mass.sum(1)
        check((denom > 0).all(), "empty condition")
        result[src,tag] = (mass * (val[None,:]>cut[:,None])).sum(1) / denom
    return {(src,group):np.mean([result[src,tag] for tag in tags],axis=0)
            for src,group,tags in summary_groups()}


def main():
    names, _, packs = collect()
    spec = P["bootstrap"]
    weights = resample(packs, spec["repeats"], spec["seed"])
    weights = {k:np.vstack([np.ones(len(w[0]),dtype=int),w]) for k,w in weights.items()}
    vec = {}
    for m in ("difference","log_difference","md_signed","with_feature","nll_with","mse_difference"):
        vec[m] = estimates(packs, weights, names.index(m))
    out = []
    for src, group, _ in summary_groups():
        for a,b in [("difference",None),("log_difference",None),("md_signed",None),
                    ("log_difference","difference"),("log_difference","mse_difference"),
                    ("difference","with_feature"),("log_difference","nll_with"),
                    ("difference","md_signed"),("log_difference","md_signed")]:
            x = vec[a][src,group] - (vec[b][src,group] if b else 0)
            lo,hi = np.percentile(x[1:],[2.5,97.5])
            out.append(dict(source=src, conditions=group, measured=a, subtract=b or "",
                            tpr5=x[0], low=lo, high=hi, repeats=spec["repeats"]))
            if b in (None,"difference","mse_difference") and group in ("eight","six"):
                print(src, group, a, b or "",np.round(np.array([x[0],lo,hi])*100,2))
    save("intervals.csv", out)
    write(OUT/"intervals.json", dict(code=digest(HERE/"intervals82.py"),
          table=digest(OUT/"intervals.csv"), scope=digest(OUT/"report.json"),
          scenes=len(np.unique(packs["normal"]["scene"])),bootstrap=spec))


if __name__=="__main__":
    main()
