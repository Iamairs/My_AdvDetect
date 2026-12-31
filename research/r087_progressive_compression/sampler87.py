"""Ablate only the conditional sampling distribution. Reuse the frozen compact metric."""
import yaml

from pack87 import J, HERE, OUT, base, local, exp, torch, np, read, digest, check, write
from local87 import pixels, hash_array, transfer_manifest
from checks87 import lock, bind, store_group, restore, summarize
from probes071 import polytope, mask_proj, EPS
from data058 import encode


Q = yaml.safe_load((HERE / "sampler.yaml").read_text(encoding="utf-8"))
DEST = OUT / Q["output"]
NAMES = ["conditional", "histogram", "uniform"]


def histogram(d):
    idx = local.prior.split(d)["fit"]
    x = d.clean("fit")[idx]
    check(len(x) == 512 and Q["levels"] == local.prior.OP["proj"]["levels"], "normal histogram")
    counts = np.zeros(Q["levels"])
    for part in torch.from_numpy(x).split(local.C["batch"]):
        _, _, w, t, _ = polytope(part, mask_proj("cpu"))
        pos = t[w > EPS].double().numpy() * (len(counts)-1)
        left = np.floor(pos).astype(int)
        np.add.at(counts, left, 1.+left-pos)
        np.add.at(counts, np.minimum(left+1, len(counts)-1), pos-left)
    check(np.all(counts > 0), "empty bin")
    return counts / counts.sum()


class Marginal(local.Detector):
    def __init__(self, parent, hist):
        self.classifier = parent.classifier
        self.p = parent.p
        self.draws = parent.draws
        self.cdf = torch.tensor(hist.cumsum(), dtype=self.draws.dtype, device=self.draws.device)
        check(Q["draws"] == local.A["draws"], "replicates")

    @torch.inference_mode()
    def batch(self, images):
        raw = self.draws
        grid = torch.searchsorted(self.cdf, raw.contiguous()).clamp_max(len(self.cdf)-1)
        grid = grid.float() / (len(self.cdf)-1)
        results = {}
        scores, sizes = [], []
        # Marginal and uniform choices depend only on the prescribed random numbers.
        for mode, random in (("histogram", grid), ("uniform", raw)):
            mask = mask_proj(images.device)
            _, mid, span, _, sign = polytope(images, mask)
            directions = random.expand(len(images), -1, -1, -1).permute(0, 3, 1, 2)
            levels = (span * local.prior.OP["proj"]["bins_per_unit"]).round().clamp_min(1)
            step = ((directions * levels).round()/levels - .5) * span * mask
            p = (mid[:, None] + step[:, :, None] * sign[:, None]).clamp(0., 1.)
            views = torch.nn.functional.pixel_shuffle(p.flatten(0, 1), 2).unflatten(0, directions.shape[:2])
            obs = torch.cat([images[:, None], views], 1)
            n, m = obs.shape[:2]
            blocks = [encode(self.classifier, part) for part in obs.flatten(0, 1).split(local.C["view_batch"])]
            deep = torch.cat([r["deep"] for r in blocks]).reshape(n, m, -1)
            cls = torch.cat([r["z"] for r in blocks]).argmax(1).reshape(n, m)
            x = (deep - self.p["means"][cls]) / self.p["sd"]
            delta = x[:, 0] - x[:, 1:].mean(1)
            scores.append(((delta @ self.p["precision"]) * delta).mean(1))
            sizes.append((views-images[:, None]).square().flatten(1).mean(1).sqrt())
            results[mode+"_views"] = cls
        results.update(values=torch.stack(scores, 1), rms=torch.stack(sizes, 1))
        return {k: v.cpu().numpy() for k, v in results.items()}


def attach(x, ref):
    for m in NAMES[1:]:
        np.testing.assert_array_equal(x[m+"_views"][:, 0], ref["views"][:, 0])
    x["views"] = ref["views"]
    x["values"] = np.column_stack([ref["values"][:, J], x["values"]])


def validate(p):
    for m in NAMES[1:]:
        np.testing.assert_array_equal(p[m+"_views"][:, 0], p["views"][:, 0])
    check(np.isfinite(p["values"]).all() and (p["values"] >= 0).all(), "nonfinite")


def prepare():
    parent, cuts = exp.prepare()
    d = local.prior.source_data()
    freq = histogram(d)
    model = Marginal(parent, freq)
    identity = dict(source=bind("sampler87.py", "sampler.yaml"), metric=digest(exp.DEST / "lock.json"))
    if not (DEST / "lock.json").exists():
        x = model.run(d.clean("cal17"), d.Pace())
        with np.load(exp.DEST / "cal17.npz", allow_pickle=False) as ref:
            attach(x, ref)
        lock(DEST, identity, NAMES, histogram=freq, **x)
    with np.load(DEST / "cal17.npz", allow_pickle=False) as src:
        np.testing.assert_array_equal(freq, src["histogram"])
    fixed = lock(DEST, identity, NAMES)
    check(fixed[0] == cuts[J], "original threshold")
    print("fixed", fixed, flush=True)
    return model, fixed


def evaluate(model, link):
    data = restore(exp.DEST, dict(lock=digest(exp.DEST / "lock.json"),
                                  parent=digest(exp.prev.DEST / "evaluation.json")))
    hashes = read(exp.DEST / "evaluation.json")["groups"]
    d = base.old.reader()
    normal, manifest, pace = d.clean("normal"), transfer_manifest(d), d.Pace()
    (DEST / "scores").mkdir(exist_ok=True)
    groups = {}
    for tag, raw in data.items():
        file = DEST / "scores" / (tag+".npz")
        if file.with_suffix(".json").exists():
            old = read(file.with_suffix(".json"))
            check(old["link"] == link and old["sha"] == digest(file), tag)
            groups[tag] = old
            continue
        x = pixels(tag, raw, d, normal, manifest)
        check(hash_array(x) == hashes[tag]["pixels"], tag)
        obs = model.run(x, pace)
        attach(obs, raw)
        groups[tag] = store_group(DEST, obs, raw, tag, link, peak=pace.maximum, pixels=hash_array(x))
        print(tag, len(x), pace.maximum, flush=True)
    write(DEST / "evaluation.json", dict(link=link, groups=groups))


def main():
    model, cuts = prepare()
    link = dict(lock=digest(DEST / "lock.json"), parent=digest(exp.DEST / "evaluation.json"))
    if not (DEST / "evaluation.json").exists():
        evaluate(model, link)
    summarize(DEST, NAMES, Q, cuts, link, validate)


if __name__ == "__main__":
    main()
