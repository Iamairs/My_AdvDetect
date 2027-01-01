"""Test-only Haar energy and a lower bound on the remaining distance to paired clean images."""
from observe89 import (P, PRIMARY, DEST, OUT, DEVICE, np, torch, start, get, checker, Source, paced,
                       save, signature, check, write, digest, hash_array, load, Archive, binding)
from controls89 import C, cells


def hh(x):
    # Half the checkerboard sites. This is the coefficient of a unit norm 2x2 basis function.
    return (cells(x)*x.new_tensor(C["directions"]["diagonal"])).sum(-1)*.5*checker(x[:, 0])[:, None]


def energy(x):
    return x.square().flatten(2).sum(2)


@torch.inference_mode()
def measure(src, sampler, x, clean=None):
    output = []
    for first in range(0, len(x), src.batch):
        with paced(src.pace):
            sl = slice(first, first+src.batch)
            t = torch.from_numpy(x[sl]).to(DEVICE)[:, None]
            v = sampler(t[:, 0])
            h, change = hh(t), hh(v-t)
            original = energy(h)
            moved = energy(h+change)
            torch.testing.assert_close(energy(v-t), energy(change), rtol=3.e-6, atol=1.e-8)
            result = dict(hh=original[:, 0], power_ratio=moved.mean(1)/original[:, 0],
                          mean_square_shift=energy(change).mean(1)/original[:, 0],
                          rms=(v-t).square().flatten(1).mean(1).sqrt())
            if clean is not None:
                c = torch.from_numpy(clean[sl]).to(DEVICE)[:, None]
                d, dc = t-c, hh(t-c)
                total = energy(d)
                orthogonal = total-energy(dc)
                raw = energy(v-c)
                torch.testing.assert_close(raw, orthogonal+energy(dc+change), atol=1.e-7, rtol=4.e-6)
                check((raw+1.e-7 >= orthogonal).all(), "bound")
                result.update(min_relative_l2=(orthogonal/total).sqrt()[:, 0],
                              residual=(raw/total).sqrt().mean(1),
                              residual_of_average=(energy(v.mean(1, keepdim=True)-c)/total).sqrt()[:, 0],
                              hh_fraction_change=(energy(dc)/total)[:, 0],
                              clean_relative_power=(original/energy(hh(c)))[:, 0])
            output.append({k: v.cpu().numpy() for k, v in result.items()})
    return {k: np.concatenate([e[k] for e in output]) for k in output[0]}


def main():
    start()
    records, bounds, files = [], [], {}
    for ds, tag in P["conditions"].items():
        src = Source(ds)
        sampler, _ = get(src)
        archive = Archive(src)
        x, keys = src.images("normal")
        clean, meta = load(OUT / ds / PRIMARY, "normal", binding(ds, PRIMARY))
        check(hash_array(x) == meta["pixels"], "original")
        a, info, _ = archive.load(PRIMARY, tag)
        pos, link = load(OUT / ds / PRIMARY, tag, binding(ds, PRIMARY))
        check(hash_array(a) == link["pixels"] and pos["valid"].all(), tag)
        ix = np.searchsorted(keys["ids"], info["ids"])
        np.testing.assert_array_equal(keys["ids"][ix], pos["ids"])
        base = measure(src, sampler, x)
        out = measure(src, sampler, a, x[ix])
        np.testing.assert_allclose(base["rms"], clean["rms"], atol=2.e-7, rtol=1.e-6)
        np.testing.assert_allclose(out["rms"], pos["rms"], atol=2.e-7, rtol=1.e-6)
        for key, subset in (("normal", base), ("matched", {k: b[ix] for k, b in base.items()}), ("pgd", out)):
            records.append(dict(dataset=ds, role=key, n=len(subset["hh"]), power=np.median(subset["power_ratio"]),
                                shift=np.median(subset["mean_square_shift"]), rms255=255*np.median(subset["rms"])))
        bounds.append(dict(dataset=ds, n=len(ix), minimum=np.min(out["min_relative_l2"]),
                           **{k: np.median(out[k]) for k in ("min_relative_l2", "residual", "residual_of_average",
                                                               "hh_fraction_change", "clean_relative_power")}))
        file = DEST / ds / "power.npz"
        np.savez_compressed(file, normal_ids=keys["ids"], ids=pos["ids"], **{"normal_"+k: v for k,v in base.items()},
                            **out)
        files[ds] = digest(file)
        print(ds, "ratios", [round(float(r["power"]), 4) for r in records[-3:]], bounds[-1], flush=True)
    save("test_energy.csv", records)
    save("residual.csv", bounds)
    write(DEST / "residual.json", dict(code=signature("controls89.py", "residual89.py"), files=files,
          energy=digest(DEST / "test_energy.csv"), bounds=digest(DEST / "residual.csv")))


if __name__ == "__main__":
    main()
