"""On normal development images only, match the absolute change at every pixel."""
from observe89 import (P, K, PRIMARY, DEST, DEVICE, np, torch, start, detector, encode, difference,
                       geom, inner, checker, Source, paced, save, signature, check, write, digest, hash_array)

C = P["control"]


def cells(x):
    # The last dimension indexes top-left, top-right, bottom-left, bottom-right.
    n, v, c, h, w = x.shape
    return x.reshape(n, v, c, h//2, 2, w//2, 2).transpose(4, 5).flatten(5)


def restore(c):
    n, v, chan, h, w, _ = c.shape
    return c.reshape(n, v, chan, h, w, 2, 2).transpose(4, 5).reshape(n, v, chan, 2*h, 2*w)


def contrast(det, x, copies):
    out = encode(det, torch.cat([x[:, None], copies], 1))
    h, z = out["h"], out["z"]
    d = difference(h)
    view = z.argmax(2)
    return dict(held=inner(det, d, d), raw=d.square().mean(1),
                changed=(view[:, 1:] != view[:, :1]).any(1),
                pixels=geom(torch.cat([x[:, None], copies], 1))[1])


@torch.inference_mode()
def batch(det, x):
    c = cells(x[:, None])
    torch.testing.assert_close(x, restore(c)[:, 0], rtol=0., atol=0.)
    v = det.sampler(x)
    obs = cells(v)
    t = (obs-c)[..., :1]
    sign = x.new_tensor(C["directions"]["diagonal"])
    torch.testing.assert_close(obs-c, t*sign, atol=2.5e-7, rtol=0.)
    for pair in ((0, 1), (0, 2), (2, 3), (1, 3)):
        check((obs-c)[..., list(pair)].sum(-1).abs().max().item() < 3.e-7, "sums")
    # The same signed coefficients and sites for all four Haar modes. Enforce a common feasible radius.
    radius = torch.minimum(c, 1.-c).amin(-1, keepdim=True)
    t = t.clamp(min=-radius, max=radius)
    panel = {"original": contrast(det, x, v)}
    reference = None
    for k, values in C["directions"].items():
        d = t*x.new_tensor(values)
        y = restore(c + d)
        check(y.min() >= 0 and y.max() <= 1, k)
        if reference is None:
            reference = d.abs()
        torch.testing.assert_close(d.abs(), reference, rtol=0., atol=0.)
        panel[k] = contrast(det, x, y)
        torch.testing.assert_close(panel[k]["pixels"], panel["diagonal"]["pixels"], atol=1.e-9, rtol=2.e-6)
    # Use the real outputs here, without the radius matching above.
    peak = checker(x)[0, 0]
    selected = c[..., peak, :]
    draw = obs[..., peak, :]
    diag = (selected*sign).sum(-1)
    energy = selected.square().sum((-1, -2, -3))
    hc = diag.square().sum((-1, -2))/4
    before = selected.square().sum(-1)
    after = draw.square().sum(-1)
    rel_energy = (after-before).abs().sum((-1, -2))/energy
    extra = dict(hh_fraction=(hc/energy).flatten(), abs_power_shift=rel_energy.mean(1))
    return {k: v.cpu().numpy() for k, v in dict(extra, **{k+"_"+m: a for k, value in panel.items()
                                                         for m, a in value.items()}).items()}


def main():
    start()
    folder = DEST / "control"
    folder.mkdir(exist_ok=True)
    rows, files = [], {}
    for ds in P["conditions"]:
        src = Source(ds)
        x, info = src.images(C["group"])
        ix = np.sort(np.random.default_rng(C["seed"]).choice(len(x), C["count"], replace=False))
        for name in [PRIMARY] + ([P["comparator"]] if ds == "mstar" else []):
            det = detector(src, name)
            results = []
            for b in torch.from_numpy(x[ix]).split(src.batch):
                with paced(src.pace):
                    results.append(batch(det, b.to(DEVICE)))
            a = {k: np.concatenate([v[k] for v in results]) for k in results[0]}
            check(all(len(v) == len(ix) and np.isfinite(v).all() for v in a.values()), "finite")
            path = folder / (ds+"_"+name+".npz")
            np.savez_compressed(path, **a, ids=info["ids"][ix])
            files[path.name] = dict(hash=digest(path), images=hash_array(x[ix]))
            for k in ("original", *C["directions"]):
                def median(field):
                    return float(np.median(a[k+"_"+field]))
                rows.append(dict(dataset=ds, model=name, mode=k, n=len(ix), held=median("held"),
                                 raw=median("raw"), rms255=255*np.sqrt(median("pixels")),
                                 switches=a[k+"_changed"].sum(), hh_fraction=np.median(a["hh_fraction"]),
                                 abs_power_shift=np.median(a["abs_power_shift"])))
            print(ds, name, "HH", round(np.median(a["hh_fraction"])*100, 3),
                  "median scores", np.round([r["held"] for r in rows[-5:]], 7),
                  "flips", [int(r["switches"]) for r in rows[-5:]], flush=True)
            del det
    save("control.csv", rows)
    write(folder / "record.json", dict(code=signature("controls89.py"), files=files,
          csv=digest(DEST / "control.csv")))


if __name__ == "__main__":
    main()
