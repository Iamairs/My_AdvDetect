"""Check all disagreements with archived predictions by a separate float64 forward pass."""
from common88 import (DATASETS, OUT, HERE, DEVICE, np, torch, digest, hash_array, check,
                      paced, write, save, Source, classify, setup)
from evaluate88 import Archive, tags, load, binding, frozen
from fit88 import get, validate


@torch.inference_mode()
def predictions(net, src, x):
    result = []
    # Small batches keep the double-precision VGG check within the laptop's memory.
    for t in torch.from_numpy(x).split(4):
        with paced(src.pace):
            result.append(net(t.to(device=DEVICE, dtype=torch.float64)).cpu().numpy())
    return np.concatenate(result)


def run(src, archive, name):
    ds = src.ds
    link = binding(ds, name)
    path = OUT / ds / name
    changed = []
    for tag in tags(ds):
        raw, rec = load(path, tag, link)
        current = raw["views"][:, 0]
        use = (current != raw["archived"]) | ~raw["valid"]
        if use.any():
            changed.append((tag, raw, rec, use))
    if not changed:
        return []
    net = classify(ds, name, src).double()
    out = []
    for tag, raw, rec, use in changed:
        x, k, _ = archive.load(name, tag)
        check(hash_array(x) == rec["pixels"], tag)
        np.testing.assert_array_equal(k["ids"], raw["ids"])
        z = predictions(net, src, x[use])
        top = np.sort(z, axis=1)[:, -2:]
        lab = raw["label"][use]
        adv = tag not in ("normal", "external")
        if adv:
            pair_ids = k["ids"][use]
            base = archive.raw[pair_ids] if ds == "mstar" else archive.raw[np.searchsorted(archive.ids, pair_ids)]
            correct = predictions(net, src, base).argmax(1) == lab
        for i, row in enumerate(np.flatnonzero(use)):
            y = int(z[i].argmax())
            out.append(dict(dataset=ds, target=name, sample=tag, sample_id=int(k["ids"][row]), label=int(lab[i]),
                            prior=int(raw["archived"][row]), f32=int(raw["views"][row,0]), f64=y,
                            gap32=float(-raw["values"][row,5]), gap64=float(top[i,1]-top[i,0]),
                            valid32=int(raw["valid"][row]), valid64=int(correct[i] and y != lab[i]) if adv else 1))
        print(ds, name, tag, "checked", int(use.sum()), "matches single",
              int((z.argmax(1) == raw["views"][use, 0]).sum()), flush=True)
    return out


def main():
    setup()
    frozen()
    rows = []
    for ds in DATASETS:
        src = Source(ds)
        _, sha = get(src)
        archive = Archive(src)
        for name in src.spec["targets"]:
            meta = validate(src, name, sha)
            check(meta["link"]["names"][5] == "margin", name)
            rows.extend(run(src, archive, name))
    save("precision.csv", rows)
    write(OUT / "precision.json", dict(report=digest(OUT / "report.json"), code=digest(HERE / "precision88.py"),
          table=digest(OUT / "precision.csv"), checked=len(rows),
          prediction_difference=sum(r["f64"] != r["f32"] for r in rows),
          changed_validity=sum(r["valid32"] != r["valid64"] for r in rows)))


if __name__ == "__main__":
    main()
