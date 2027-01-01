"""Explain the VGG normal high scores using only the clean split and fixed parameters."""
from common88 import (OUT, HERE, R, DATASETS, DEVICE, np, torch, setup, Source, check, digest,
                      hash_array, paced, save, write)
from fit88 import Detector, get, validate
from evaluate88 import binding, frozen, load


@torch.inference_mode()
def count_active(x, det):
    batches = []
    for images in torch.from_numpy(x).split(R["max_forward"]):
        with paced(det.src.pace):
            batches.append(det.forward(images.to(DEVICE))["h"].cpu().numpy())
    return np.concatenate(batches)


@torch.inference_mode()
def decompose(x, det, rare):
    data = []
    mu, sd, inv = (det.params["h_"+k] for k in ("means", "sd", "precision"))
    def norm(d):
        return ((d @ inv) * d).mean(1)
    for images in torch.from_numpy(x).split(det.src.batch):
        with paced(det.src.pace):
            t = images.to(DEVICE)
            obs = torch.cat([t[:, None], det.sampler(t)], 1)
            parts = [det.forward(piece) for piece in obs.flatten(0, 1).split(R["max_forward"])]
            h, z = [torch.cat([p[k] for p in parts]).reshape(*obs.shape[:2], -1) for k in ("h", "z")]
            residual = (h - mu[z.argmax(2)]) / sd
            d = residual[:, 0]-residual[:, 1:].mean(1)
            raw = norm(d)
            no_rare = norm(d.masked_fill(rare, 0.))
            energy = d.square().sum(1)
            ratio = d[:, rare].square().sum(1)/energy.clamp_min(1.e-20)
            data.append(torch.stack((raw, no_rare, ratio), 1).cpu().numpy())
    return np.concatenate(data)


def evaluate(ds):
    name = "vgg19"
    path = OUT / ds / name
    src = Source(ds)
    sampler, sha = get(src)
    meta = validate(src, name, sha)
    det = Detector(src, name, sampler)
    det.restore(path)
    fit = count_active(src.images("fit")[0], det)
    check(meta["fit"]["features"]["h"] == hash_array(fit), ds)
    check(fit.min() >= 0., "VGG features")
    n = (fit > 0).sum(0)
    # Descriptive diagnostic only. Keep the original precision matrix and alarm threshold.
    rare = (n > 0) & (n < .01*len(fit))
    mask = torch.tensor(rare, device=DEVICE)
    cut = meta["cutoffs"][0]
    rows = []
    samples = ["cal17", "normal"] + (["external"] if ds == "mstar" else [])
    for key in samples:
        if key == "cal17":
            with np.load(path / "cal.npz", allow_pickle=False) as q:
                expected = q["values"][:, 0]
            x = src.images(key)[0]
        else:
            pack, rec = load(path, key, binding(ds, name))
            x = src.d.external()[pack["ids"]] if key == "external" else src.images(key)[0]
            check(hash_array(x) == rec["pixels"], key)
            expected = pack["values"][:, 0]
        a, b, r = decompose(x, det, mask).T
        np.testing.assert_allclose(a, expected, rtol=1.e-5)
        fp = a > cut
        rows.append(dict(dataset=ds, target=name, sample=key, n=len(a), fit=len(fit), dead=(n == 0).sum(),
                         rare=rare.sum(), cutoff=cut, median=np.median(a), above=fp.sum(),
                         rare_fraction_above=np.median(r[fp]), rare_fraction_below=np.median(r[~fp]),
                         remaining_above=((b > cut) & fp).sum(), new_above=((b > cut) & ~fp).sum()))
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    setup()
    frozen()
    results = []
    for dataset in DATASETS:
        results.extend(evaluate(dataset))
    save("tails.csv", results)
    write(OUT / "tails.json", dict(code=digest(HERE / "tails88.py"), report=digest(OUT / "report.json"),
          table=digest(OUT / "tails.csv")))
