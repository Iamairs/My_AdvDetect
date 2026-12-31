"""A common step size for the histogram, set on normal development chips before calibration."""
import yaml
from torch.nn import functional as F

from pack87 import HERE, OUT, base, local, exp, torch, np, read, digest, check, write
from local87 import pixels, hash_array, transfer_manifest
from checks87 import lock, bind, store_group, restore, summarize
from probes071 import polytope, mask_proj, proj_draws
from data058 import encode
import sampler87 as control


Q = yaml.safe_load((HERE / "amplitude.yaml").read_text(encoding="utf-8"))
DEST = OUT / Q["output"]
NAMES = [*control.NAMES, "histogram_matched"]


class Matched(local.Detector):
    def __init__(self, model):
        self.classifier, self.p = model.classifier, model.p
        bins = len(model.cdf)
        idx = torch.searchsorted(model.cdf, model.draws.contiguous()).clamp_max(bins-1)
        self.draws = idx.float().permute(0, 3, 1, 2) / (bins-1)
        self.alpha = 1.0

    def images(self, x):
        mask = mask_proj(x.device)
        _, mid, width, t, sign = polytope(x, mask)
        levels = (width*Q["grid"]).round().clamp_min(1)
        mix = t + self.alpha * (self.draws-t)
        step = ((mix*levels).round()/levels-.5)*width*mask
        p = (mid[:, None] + step[:, :, None]*sign[:, None]).clamp(0., 1.)
        return F.pixel_shuffle(p.flatten(0, 1), 2).unflatten(0, step.shape[:2])

    @torch.inference_mode()
    def batch(self, images):
        views = self.images(images)
        obs = torch.cat([images[:, None], views], 1)
        n, m = obs.shape[:2]
        out = [encode(self.classifier, part) for part in obs.flatten(0, 1).split(local.C["view_batch"])]
        y = torch.cat([r["z"] for r in out]).argmax(1).reshape(n, m)
        x = torch.cat([r["deep"] for r in out]).reshape(n, m, -1)
        h = (x-self.p["means"][y])/self.p["sd"]
        diff = h[:, 0]-h[:, 1:].mean(1)
        score = ((diff @ self.p["precision"])*diff).mean(1)
        rms = (views-images[:, None]).square().flatten(1).mean(1).sqrt()
        return dict(score=score.cpu().numpy(), rms=rms.cpu().numpy(), matched_views=y.cpu().numpy())


@torch.inference_mode()
def match(model, d, net):
    x = d.clean("dev")[local.prior.split(d)["dev"]]
    check(len(x) == 128, "normal development subset")
    parts = [b.to(local.DEVICE) for b in torch.from_numpy(x).split(local.C["batch"])]

    def measure(conditional):
        values = []
        for batch in parts:
            v = proj_draws(batch, net, local.plans(local.DEVICE)["proj"])[0] if conditional else model.images(batch)
            values.append((v-batch[:, None]).square().flatten(1).mean(1).sqrt().cpu().numpy())
        return float(np.median(np.concatenate(values)))

    target = measure(True)
    lo, hi = 0., 1.
    check(measure(False) >= target, "target out of range")
    for _ in range(Q["steps"]):
        model.alpha = .5*(lo+hi)
        if measure(False) < target:
            lo = model.alpha
        else:
            hi = model.alpha
    return dict(alpha=model.alpha, target=target, actual=measure(False))


def attach(obs, raw):
    np.testing.assert_array_equal(obs["matched_views"][:, 0], raw["views"][:, 0])
    obs["values"] = np.column_stack((raw["values"], obs["score"]))


def prepare():
    ctrl, ref_cuts = control.prepare()
    model = Matched(ctrl)
    d = local.prior.source_data()
    identity = dict(source=bind("amplitude87.py", "amplitude.yaml"), ref=digest(control.DEST / "lock.json"))
    if not (DEST / "lock.json").exists():
        net = local.learned(local.A["seed"], local.A["name"])
        settings = match(model, d, net)
        print("normal development", settings, flush=True)
        x = model.run(d.clean("cal17"), d.Pace())
        with np.load(control.DEST / "cal17.npz", allow_pickle=False) as raw:
            attach(x, raw)
        lock(DEST, identity, NAMES, **settings, **x)
    fixed = lock(DEST, identity, NAMES)
    with np.load(DEST / "cal17.npz", allow_pickle=False) as f:
        model.alpha = float(f["alpha"])
    np.testing.assert_array_equal(fixed[:-1], ref_cuts)
    return model, fixed


def evaluate(model, link):
    data = restore(control.DEST, dict(lock=digest(control.DEST / "lock.json"),
                                     parent=digest(exp.DEST / "evaluation.json")))
    hashes = read(control.DEST / "evaluation.json")["groups"]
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
    link = dict(lock=digest(DEST / "lock.json"), parent=digest(control.DEST / "evaluation.json"))
    if not (DEST / "evaluation.json").exists():
        evaluate(model, link)
    summarize(DEST, NAMES, Q, cuts, link, lambda d: np.testing.assert_array_equal(d["score"], d["values"][:, -1]))


if __name__ == "__main__":
    main()
