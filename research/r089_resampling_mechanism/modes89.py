"""Normal-only check with independently drawn, energy-matched 2x2 perturbations."""
import yaml

from observe89 import (HERE, P, K, PRIMARY, DEST, DEVICE, np, torch, start, detector, encode, inner,
                       checker, Source, paced, save, signature, check, write, digest, read)
from controls89 import C, cells, restore
from advdetect.datasets.phoenix import read_display_amplitude

Q = yaml.safe_load((HERE / "checks.yaml").read_text(encoding="utf-8"))


def shares(x):
    # Spatial high-pass energy fractions. Channels stay separate. Ignore the last unmatched edge.
    w, h = (2*(i//2) for i in x.shape[-2:])
    z = x[:, :w, :h].astype(float).reshape(len(x), w//2, 2, h//2, 2).transpose(0,1,3,2,4).reshape(-1, 4)
    energies = {k: np.sum((z @ coef)**2)/4 for k, coef in C["directions"].items()}
    total = sum(energies.values())
    np.testing.assert_allclose(total, (z*z).sum(), rtol=1.e-10)
    ac = total-energies["common"]
    return dict(hh_total=energies["diagonal"]/total, hh_detail=energies["diagonal"]/ac,
                lr_detail=energies["horizontal"]/ac, ud_detail=energies["vertical"]/ac)


def inspect(src, ix, images):
    out = []
    header = src.d.manifest() if src.ds == "mstar" else None
    for j, idx in enumerate(ix):
        out.append(dict(dataset=src.ds, version="input", **shares(images[j])))
        if header is None:
            continue
        row = src.d.records()[C["group"]][idx]
        path = src.d.checked(HERE.parents[1] / header["raw_root"] / row["source"], row["source_sha256"])
        raw = read_display_amplitude(path)
        check(raw.shape == (row["display_rows"], row["display_cols"]), "Phoenix layout")
        out.append(dict(dataset=src.ds, version="native", **shares(raw[None])))
    return out


@torch.inference_mode()
def batch(det, x, gen):
    c = cells(x[:, None])
    s = c.size(-2)
    sign = 2*torch.randint(0, 2, (len(x), K, 1, s, s, 1), generator=gen, device=DEVICE)-1.
    limit = torch.minimum(c, 1.-c).amin(-1, keepdim=True)
    t = sign*torch.clamp_max(limit, Q["uniform_step_255"]/255.)*checker(x)[..., None]
    results = {}
    for key, pattern in C["directions"].items():
        views = restore(c + t*x.new_tensor(pattern))
        check(views.min() >= 0 and views.max() <= 1, key)
        torch.testing.assert_close(cells(views-x[:, None]).abs(), t.abs().expand(*t.shape[:-1], 4),
                                   atol=1.e-7, rtol=0.)
        feats = encode(det, torch.cat([x[:, None], views], 1), True)
        for pos in ("conv1", "layer1", "layer4", "h"):
            if pos in feats:
                d = feats[pos][:, :1]-feats[pos][:, 1:]
                results[key+"_"+pos] = d.square().mean((1, 2))
        h = feats["h"]
        d = h[:, :1]-h[:, 1:]
        results[key+"_held"] = inner(det, d, d).mean(1)
        z = feats["z"].argmax(2)
        results[key+"_flip"] = (z[:, :1] != z[:, 1:]).any(1)
        del feats
    return {k: v.cpu().numpy() for k, v in results.items()}


def main():
    start()
    draws, summary, profiles, files = [], [], [], {}
    folder = DEST / "control"
    parent = read(folder / "record.json")
    check(parent["code"] == signature("controls89.py"), "matched input control")
    for ds in P["conditions"]:
        src = Source(ds)
        x, info = src.images(C["group"])
        ix = np.sort(np.random.default_rng(C["seed"]).choice(len(x), C["count"], replace=False))
        profiles.extend(inspect(src, ix, x[ix]))
        for name in [PRIMARY] + ([P["comparator"]] if ds == "mstar" else []):
            det = detector(src, name)
            path = folder / (ds+"_"+name+".npz")
            check(parent["files"][path.name]["hash"] == digest(path), path)
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(info["ids"][ix], f["ids"])
                first = dict(f)
            gen = torch.Generator(device=DEVICE).manual_seed(Q["direction_seed"])
            results = []
            for b in torch.from_numpy(x[ix]).split(src.batch):
                with paced(src.pace):
                    results.append(batch(det, b.to(DEVICE), gen))
            a = {k: np.concatenate([v[k] for v in results]) for k in results[0]}
            file = folder / (ds+"_"+name+"_random.npz")
            np.savez_compressed(file, **a, ids=info["ids"][ix])
            files[file.name] = digest(file)
            for kind, raw in (("conditional", first), ("random", a)):
                for mode in C["directions"]:
                    for field in ("conv1", "layer1", "layer4", "h", "raw", "held"):
                        k = mode+"_"+field
                        if k not in raw:
                            continue
                        v = raw[k]
                        diag = raw["diagonal_"+field]
                        summary.append(dict(dataset=ds, target=name, setup=kind, mode=mode,
                            layer=field, n=len(v), median=np.median(v), factor=np.median(v)/np.median(diag),
                            higher=int((v > diag).sum())))
            print(ds, name, [round(float(r["factor"]), 3) for r in summary
                  if r["target"] == name and r["dataset"] == ds and r["layer"] == "held"], flush=True)
            del det
    for ds, version in sorted(set((r["dataset"], r["version"]) for r in profiles)):
        rows = [r for r in profiles if r["dataset"] == ds and r["version"] == version]
        result = {k: np.median([r[k] for r in rows]) for k in ("hh_detail","hh_total","lr_detail","ud_detail")}
        draws.append(dict(dataset=ds, version=version, n=len(rows), **result))
        print(ds, version, result, flush=True)
    save("modes.csv", summary)
    save("structure.csv", draws)
    write(folder / "modes.json", dict(code=signature("controls89.py", "checks.yaml", "modes89.py"),
          files=files, control=digest(folder / "record.json"), profiles=digest(DEST / "structure.csv"),
          tables=digest(DEST / "modes.csv")))


if __name__ == "__main__":
    main()
