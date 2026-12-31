"""Paired metrics and the fraction of labels that survive compression."""
from common87 import (base, OUT, HERE, P, S, DIMS, save, np, check, read, write, digest, indices)
from score87 import SCORES, VARIANTS
from calibrate87 import frozen
from report85 import report


def collect():
    _, cuts = frozen()
    meta = read(OUT / "evaluation.json")
    check(meta["lock"] == digest(OUT / "lock.json") and
          meta["reference"] == digest(base.OUT / "evaluation.json") and
          meta["code"] == digest(HERE / "evaluate87.py"), "evaluation registry")
    packs = {}
    for tag, item in meta["groups"].items():
        file = OUT / "scores" / (tag+".npz")
        check(item["sha"] == digest(file), tag)
        with np.load(file, allow_pickle=False) as f:
            packs[tag] = dict(f)
        check(len(packs[tag]["pred"]) == item["n"], tag)
    return packs, cuts, indices(packs["normal"]["values"], S["alpha"])


def retention(packs):
    records = []
    with np.load(OUT / "source.npz", allow_pickle=False) as f:
        source = {k: {s[len(k)+1:]: f[s] for s in f.files if s.startswith(k+"_")} for k in ("dev", "cal17")}
    for tag, x in {**source, **packs}.items():
        ok = x["label"] == x["pred"]
        groups = {"all": np.ones_like(ok)}
        if tag in ("normal", "external"):
            groups.update(correct=ok, wrong=~ok)
        for v in VARIANTS:
            same = x[v+"_pred"] == x["pred"][:, None]
            for group, mask in groups.items():
                e = x[v+"_delta"][mask]
                for j, d in enumerate(DIMS):
                    records.append(dict(tag=tag, subset=group, model=v, dim=d, n=mask.sum(),
                        kept=same[mask, j].sum(), always=same[mask].all(1).sum(),
                        stable_from=same[mask, j:].all(1).sum(),
                        corrected=((~ok[mask]) & (x[v+"_pred"][mask, j] == x["label"][mask])).sum(),
                        spoiled=(ok[mask] & ~same[mask, j]).sum(), greater=(e[:, j] > 0).sum(),
                        median_delta=np.median(e[:, j]), gap_rmse=np.sqrt((e[:, j]**2).mean()),
                        median_gap=np.median(x["gap"][mask]), median_prefix_gap=np.median(x["gap"][mask]-e[:, j]),
                        logit_mse=x[v+"_logits"][mask, j].mean(), feature_mse=x[v+"_feature"][mask, j].mean()))
    save("retention.csv", records)


def main():
    packs, cuts, limits = collect()
    retention(packs)
    files = report(packs, cuts, limits, SCORES, save, P) + ("retention.csv",)
    write(OUT / "report.json", dict(evaluation=digest(OUT / "evaluation.json"),
          code=digest(HERE / "report87.py"), files={k:digest(OUT / k) for k in files}))


if __name__ == "__main__":
    main()
