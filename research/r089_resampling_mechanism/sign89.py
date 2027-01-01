"""Match the 8 changes within each 2x2 block, then randomize their common sign."""
import yaml

from observe89 import (P, PRIMARY, HERE, DEST, DEVICE, np, torch, start, detector, Source, paced, save,
                       signature, check, write, digest, read)
from controls89 import C, cells, restore, contrast

Q = yaml.safe_load((HERE / "checks.yaml").read_text(encoding="utf-8"))


@torch.inference_mode()
def swapped(det, x, gen):
    c = cells(x[:, None])
    step = cells(det.sampler(x))[..., :1]-c[..., :1]
    lim = torch.minimum(c, 1.-c).amin(-1, keepdim=True)
    t = step.clamp(min=-lim, max=lim)
    sign = 2*torch.randint(0, 2, (len(t), 1, 1, t.size(3), t.size(4), 1), generator=gen, device=DEVICE)-1.
    v = t*sign
    torch.testing.assert_close(v.abs(), t.abs(), atol=0., rtol=0.)
    torch.testing.assert_close(v.mean(1).abs(), t.mean(1).abs(), atol=0., rtol=0.)
    result = {}
    for name, pattern in C["directions"].items():
        y = restore(c + v*x.new_tensor(pattern))
        check(y.min() >= 0. and y.max() <= 1., name)
        result.update({name+"_"+k: a.cpu().numpy() for k, a in contrast(det, x, y).items()})
    return result


def main():
    start()
    parent = DEST / "control"
    rec = read(parent / "record.json")
    check(rec["code"] == signature("controls89.py"), "original")
    rows, files = [], {}
    for ds in P["conditions"]:
        src = Source(ds)
        x, info = src.images(C["group"])
        ix = np.sort(np.random.default_rng(C["seed"]).choice(len(x), C["count"], replace=False))
        for name in [PRIMARY] + ([P["comparator"]] if ds == "mstar" else []):
            det = detector(src, name)
            original = parent / (ds+"_"+name+".npz")
            check(digest(original) == rec["files"][original.name]["hash"], original)
            with np.load(original, allow_pickle=False) as f:
                np.testing.assert_array_equal(info["ids"][ix], f["ids"])
                base = dict(f)
            gen = torch.Generator(device=DEVICE).manual_seed(Q["direction_seed"])
            batches = []
            for part in torch.from_numpy(x[ix]).split(src.batch):
                with paced(src.pace):
                    batches.append(swapped(det, part.to(DEVICE), gen))
            result = {k: np.concatenate([e[k] for e in batches]) for k in batches[0]}
            save_path = parent / (ds+"_"+name+"_sign.npz")
            np.savez_compressed(save_path, **result, ids=info["ids"][ix])
            files[save_path.name] = digest(save_path)
            for mode in C["directions"]:
                np.testing.assert_allclose(result[mode+"_pixels"], base[mode+"_pixels"], atol=1.e-9, rtol=2.e-6)
                a = result[mode+"_held"]
                b = base[mode+"_held"]
                rows.append(dict(dataset=ds, target=name, mode=mode, n=len(a), true_median=np.median(b),
                            randomized_median=np.median(a), sign_factor=np.median(a)/np.median(b),
                            ratio_original=np.median(b)/np.median(base["diagonal_held"]),
                            ratio_random=np.median(a)/np.median(result["diagonal_held"]),
                            larger=(a > b).sum(), switches=result[mode+"_changed"].sum()))
            print(ds, name, "random sign / original", np.round([r["sign_factor"] for r in rows[-4:]], 3),
                  "randomized ratios", np.round([r["ratio_random"] for r in rows[-4:]], 3), flush=True)
            del det
    save("sign.csv", rows)
    write(parent / "sign.json", dict(code=signature("controls89.py", "checks.yaml", "sign89.py"),
          files=files, control=digest(parent / "record.json"), table=digest(DEST / "sign.csv")))


if __name__ == "__main__":
    main()
