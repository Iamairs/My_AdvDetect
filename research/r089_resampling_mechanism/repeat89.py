"""Sensitivity to the fixed split of checkerboard sites and to the type of archived example."""
import yaml
from observe89 import (P, HERE, PRIMARY, DEST, OUT, DEVICE, np, torch, start, detector, encode,
                       checker, Source, paced, save, signature, check, write, digest, hash_array, load,
                       Archive, binding, cosine, inner)

Q = yaml.safe_load((HERE / "checks.yaml").read_text(encoding="utf-8"))


@torch.inference_mode()
def batch(det, images, seeds):
    v = det.sampler(images)
    f = encode(det, torch.cat([images[:, None], v], 1))
    h = f["h"][:, 0]
    d = h-f["h"][:, 1:].mean(1)
    pred = f["z"].argmax(2)
    selected = checker(images)[0, 0].cpu().numpy()
    delta = []
    for seed in seeds:
        loc = np.flatnonzero(selected)
        mask = np.zeros_like(selected)
        np.put(mask, np.random.default_rng(seed).permutation(loc)[:len(loc)//2], True)
        a = torch.tensor(mask, device=DEVICE).repeat_interleave(2, 0).repeat_interleave(2, 1)
        halves = [h-encode(det, torch.where(m, v, images[:, None]))["h"].mean(1) for m in (a, ~a)]
        delta.append(cosine(det, *halves))
    return dict(views=pred.cpu().numpy(), cos=torch.stack(delta, 1).cpu().numpy(),
                held=inner(det, d, d).cpu().numpy())


def replay(det, x, ids, tag, seeds):
    ds = det.src.ds
    path = OUT / ds / PRIMARY
    data, info = load(path, tag, binding(ds, PRIMARY))
    check(hash_array(x) == info["pixels"], tag)
    np.testing.assert_array_equal(data["ids"], ids)
    batches = []
    for part in torch.from_numpy(x).split(det.src.batch):
        with paced(det.src.pace):
            batches.append(batch(det, part.to(DEVICE), seeds))
    res = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    np.testing.assert_allclose(res["held"], data["values"][:, 1], atol=1.e-8, rtol=3.e-5)
    np.testing.assert_array_equal(res["views"], data["views"])
    valid = data["valid"]
    return dict(ids=ids[valid], **{k: v[valid] for k, v in res.items()})


def record(rows, ds, tag, a, b, seeds):
    ids = b["ids"]
    ix = np.searchsorted(a["ids"], ids)
    np.testing.assert_array_equal(a["ids"][ix], ids)
    stable = (b["views"] == b["views"][:, :1]).all(1)
    for j, seed in enumerate(seeds):
        c = a["cos"][ix, j]
        p = b["cos"][:, j]
        rows.append(dict(dataset=ds, model=PRIMARY, attack=tag, seed=seed, n=len(ids),
                         normal_cos=np.median(c), perturbed_cos=np.median(p), higher=(p > c).mean(),
                         stable=stable.sum(), held_factor=np.median(b["held"])/np.median(a["held"][ix])))
        print(ds, tag, seed, len(ids), "normal/positive", np.round([np.median(c), np.median(p)], 4), flush=True)


def main():
    start()
    rows = []
    for ds, tag in P["conditions"].items():
        src = Source(ds)
        det = detector(src, PRIMARY)
        archive = Archive(src)
        # Keep original batches for numerical identity. Only the MSTAR secondary conditions use the full fold.
        clean, keys = src.images("normal")
        x, aux, _ = archive.load(PRIMARY, tag)
        orig, _ = load(OUT/ds/PRIMARY, tag, binding(ds, PRIMARY))
        check(orig["valid"].all(), ds)
        loc = np.sort(np.random.default_rng(Q["sample_seed"]).choice(len(x), Q["n_replicates"], replace=False))
        idx = np.searchsorted(keys["ids"], aux["ids"][loc])
        np.testing.assert_array_equal(keys["ids"][idx], aux["ids"][loc])
        for panel, samples in [("normal", clean[idx]), ("adv", x[loc])]:
            chosen = []
            for part in torch.from_numpy(samples).split(src.batch):
                with paced(src.pace):
                    chosen.append(batch(det, part.to(DEVICE), Q["replicate_splits"]))
            values = {k: np.concatenate([b[k] for b in chosen]) for k in chosen[0]}
            values["ids"] = aux["ids"][loc]
            if panel == "normal":
                a = values
            else:
                b = values
                np.testing.assert_array_equal(values["views"][:, 0], orig["views"][loc, 0])
        record(rows, ds, tag, a, b, Q["replicate_splits"])
        if ds == "mstar":
            seeds = [P["split_seed"]]
            norm = replay(det, clean, keys["ids"], "normal", seeds)
            for other in Q["other_mstar"]:
                x, info, _ = archive.load(PRIMARY, other)
                positive = replay(det, x, info["ids"], other, seeds)
                record(rows, ds, other, norm, positive, seeds)
        del det
    save("repeat.csv", rows)
    write(DEST / "repeat.json", dict(code=signature("checks.yaml", "repeat89.py"),
          table=digest(DEST / "repeat.csv")))


if __name__ == "__main__":
    main()
