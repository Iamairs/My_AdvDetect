"""Uniform CPU numerical replay. Use frozen thresholds and the original image lists throughout."""
from common84 import (C, P, OUT, S, HERE, ROOT, old, torch, np, check, digest, write, save, indices)
from calibrate84 import frozen
from report84 import collect
from report82 import auc
from score84 import score, SCORES


def main():
    packs, _, limits = collect()
    nets, params, cuts = frozen()
    from data058 import encode
    from base057 import INFO
    from advdetect.models.mstar import MstarResNet18
    d = old.reader()
    normal = d.clean("normal")
    weight = ROOT / INFO["checkpoint"].replace(chr(92), "/")
    check(digest(weight) == INFO["weight"], "classifier")
    model = MstarResNet18(torch.load(weight, map_location="cpu", weights_only=True)).eval().requires_grad_(False)
    direct, results = {}, []
    for key in ("normal", "external", *old.P["direct"]):
        ref = packs[key]
        if key == "normal":
            data = normal[ref["ids"]]
        else:
            raw = d.external() if key == "external" else d.cached(old.P["model"], key, normal)
            ids = d.subset(old.P["model"], key)["ids"]
            loc = {k: j for j, k in enumerate(ids)}
            data = raw[[loc[i] for i in ref["ids"]]]
        check(len(data) == len(ref["ids"]), key)
        a = [encode(model, b) for b in torch.from_numpy(data).split(C["transfer_batch"])]
        rec = {k: torch.cat([r[k] for r in a]).numpy() for k in ("early", "deep", "signed", "z")}
        np.testing.assert_array_equal(rec["z"].argmax(1), ref["pred"])
        val = score(nets, params, rec)["values"]
        direct[key] = val
        print(key, len(val), "maximum discrepancy", abs(val[:, :2] - ref["values"][:, :2]).max(0),
              "changes at fixed cut", ((val[:, :2] > cuts[:2]) != (ref["values"][:, :2] > cuts[:2])).sum(0),
              flush=True)
    neg = direct["normal"]
    roc_cut = indices(neg, S["alpha"])
    for src in [old.P["model"], *old.P["sources"]]:
        tags = old.P["direct"] if src == old.P["model"] else old.P["transfer_conditions"]
        for tag in tags:
            key = tag if src == old.P["model"] else src + "__" + tag
            # Transfer features already computed on CPU in evaluate84.
            y = direct[key] if key in direct else packs[key]["values"]
            for method in ("flow", "cosine", "endpoint_avg", "regression", "md_signed"):
                j = SCORES.index(method)
                before = packs[key]["values"][:, j] > limits[j]
                after = y[:, j] > roc_cut[j]
                results.append(dict(source=src, attack=tag, method=method, n=len(y),
                                    auroc=auc(neg[:, j], y[:, j]), tpr5=after.mean(),
                                    previous_tpr5=before.mean(), flipped=int(sum(after != before)),
                                    fixed_tpr=np.mean(y[:, j] > cuts[j]),
                                    fixed_fpr=np.mean(neg[:, j] > cuts[j]),
                                    external_fpr=np.mean(direct["external"][:, j] > cuts[j])))
    save("replay.csv", results)
    write(OUT / "replay.json", dict(evaluation=digest(OUT / "evaluation.json"),
          code=digest(HERE / "replay84.py"), scores=digest(OUT / "replay.csv"),
          n_rescored=sum(len(x) for x in direct.values()), device="cpu",
          n_transfer=sum(len(v["ids"]) for k, v in packs.items() if "__" in k)))


if __name__ == "__main__":
    main()
