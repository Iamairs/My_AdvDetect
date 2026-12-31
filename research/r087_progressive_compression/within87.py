"""Compress only variation around normal class means. The classifier remains frozen."""
import copy
import time

import yaml

from common87 import HERE, OUT, T, Codec, DIMS, base, np, torch, check, read, write, digest, save
from calibrate87 import frozen
from fit87 import loss
from checks87 import bind, lock, restore, store_group, summarize
import local87 as prev
from local87 import local, gpu, pixels, transfer_manifest, hash_array


Q = yaml.safe_load((HERE / "within.yaml").read_text(encoding="utf-8"))
DEST = OUT / Q["output"]
PARENT = ["ordered_feature", "full_256", "raw_deep", "previous_neural", "previous_ridge"]
NAMES = ["within_path", "within_8", "within_256", "within_full", "within_pca", "centered",
         "held_label", "within_md", "deep_scaled", "held_md", *PARENT]


def train(variant, fit, dev):
    torch.manual_seed(T["seed"])
    net = Codec()
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["min_lr"])
    best, history = float("inf"), []
    for epoch in range(1, T["epochs"]+1):
        total = 0.
        for ii in torch.randperm(len(fit)).split(T["batch"]):
            opt.zero_grad(set_to_none=True)
            cost = loss(net, fit[ii], None, variant)
            cost.backward()
            opt.step()
            total += float(cost.detach()) * len(ii)
        with torch.no_grad():
            value = float(loss(net, dev, None, variant))
        history.append(dict(variant=variant, epoch=epoch, fit=total/len(fit), dev=value))
        if value < best:
            best, chosen, state = value, dict(epoch=epoch, dev=value), copy.deepcopy(net.state_dict())
        sched.step()
    net.load_state_dict(state)
    torch.save(state, DEST / (variant+".pt"))
    print("dev", variant, chosen, flush=True)
    return net.eval().requires_grad_(False), chosen, history


def build(par):
    DEST.mkdir(exist_ok=True)
    data, _, scenes = base.prev.normal_sets()
    np.testing.assert_array_equal(scenes, par["source_scenes"])
    source = data["fit"]
    x = source["deep"].astype(float)
    means = par["deep_means"] * par["deep_sd"] + par["deep_mu"]
    for c, mean in enumerate(means):
        np.testing.assert_allclose(x[source["label"] == c].mean(0), mean)
    a = x - means[source["label"]]
    b = data["dev"]["deep"].astype(float) - means[data["dev"]["pred"]]
    scale = np.sqrt(np.mean(a**2))
    fit, dev = (torch.as_tensor(g / scale, dtype=torch.float32) for g in (a, b))
    models, chosen, table = {}, {}, []
    for key in ("ordered", "full"):
        models[key], chosen[key], rows = train(key, fit, dev)
        table.extend(rows)
    save(DEST / "training.csv", table)
    _, u = np.linalg.eigh(a.T @ a)
    basis = torch.tensor(u[:, ::-1][:, :DIMS[-1]].copy(), dtype=dev.dtype)
    pca = torch.stack([dev @ basis[:, :d] @ basis[:, :d].T for d in DIMS], 1)
    unit = lambda v: (dev[:, None] - v).square().mean((0, 2)).numpy()
    np.savez_compressed(DEST / "params.npz", means=means, scale=scale, basis=basis.numpy(),
                        unit_net=unit(models["ordered"](dev)), unit_pca=unit(pca),
                        sd=par["deep_sd"], precision=par["deep_inv"])
    centered = x-x.mean(0)
    q, _, _ = np.linalg.svd(par["projection"], full_matrices=False)
    total = np.sum(centered**2)
    files = ("ordered.pt", "full.pt", "params.npz", "training.csv")
    write(DEST / "fit.json", dict(signature=signature(), chosen=chosen, files={k: digest(DEST/k) for k in files},
        class_fraction=1.-(a*a).sum()/total, rank9_fraction=np.sum((centered @ q[:, :9])**2)/total))


def signature():
    return dict(source=bind("within87.py", "within.yaml"), parent=digest(prev.DEST / "lock.json"))


class Within(local.Detector):
    def __init__(self):
        local.prior.setup(local.A["seed"])
        self.classifier = local.prior.checked_model()
        self.sampler = local.learned(local.A["seed"], local.A["name"])
        self.draws = local.plans(local.DEVICE)["proj"]
        with np.load(DEST / "params.npz", allow_pickle=False) as f:
            self.p = {k: gpu(v) for k, v in f.items()}
        self.nets = {}
        for key in ("ordered", "full"):
            net = Codec()
            net.load_state_dict(torch.load(DEST / (key+".pt"), map_location="cpu", weights_only=True))
            self.nets[key] = net.eval().requires_grad_(False).to(local.DEVICE)

    def observations(self, a, b, signed, cls):
        n, m = cls.shape
        obs = b.reshape(n, m, -1)
        u, p = self.p["basis"], self.p

        def difference(x):
            return x[:, 0] - x[:, 1:].mean(1)

        def norm(x):
            return difference(x).square().mean(-1)

        def md(x):
            d = difference(x / p["sd"])
            return ((d @ p["precision"]) * d).mean(1)

        def residual(v):
            rec = self.nets["ordered"](v.flatten(0, 1)).reshape(n, m, len(DIMS), -1)
            return norm(v[:, :, None] - rec) / p["unit_net"]

        x = obs - p["means"][cls]
        held = obs - p["means"][cls[:, :1]]
        z = x / p["scale"]
        net = residual(z)
        same = residual(held / p["scale"])
        # A linear projector commutes with taking the difference to the same-image reference.
        delta = difference(z)
        coeff = delta @ u
        tail = torch.stack([(delta - coeff[:, :d] @ u[:, :d].T).square().mean(1) for d in DIMS], 1)
        pca = tail / p["unit_pca"]
        full = self.nets["full"](z.flatten(0, 1), full=True).reshape_as(z)
        vals = dict(within_path=net.mean(1), within_8=net[:, 0], within_256=net[:, -1],
                    within_full=norm(z-full), within_pca=pca.mean(1), centered=norm(x),
                    held_label=same.mean(1), within_md=md(x), deep_scaled=norm(x / p["sd"]),
                    held_md=md(held))
        return dict(values=torch.stack([vals[k] for k in NAMES[:-len(PARENT)]], 1), views=cls,
                    net=net, pca=pca, raw=norm(obs))


def validate(obs):
    x = obs["values"]
    stable = (obs["views"] == obs["views"][:, :1]).all(1)
    for a, b in (("held_label", "within_path"), ("held_md", "within_md")):
        np.testing.assert_allclose(x[stable, NAMES.index(a)], x[stable, NAMES.index(b)], rtol=1.e-5)
    for key, field in (("net", "within_path"), ("pca", "within_pca")):
        np.testing.assert_allclose(obs[key].mean(1), x[:, NAMES.index(field)], rtol=1.e-6)
    np.testing.assert_allclose(obs["raw"], x[:, NAMES.index("raw_deep")], rtol=1.e-5)


def attach(obs, raw):
    np.testing.assert_array_equal(obs["views"], raw["views"])
    obs["values"] = np.column_stack([obs["values"], raw["values"][:, [prev.NAMES.index(k) for k in PARENT]]])
    validate(obs)


def prepare():
    (_, par, _), _ = frozen()
    check((prev.DEST / "lock.json").is_file(), "Run local87 first")
    reference = prev.prepare(None)
    if not (DEST / "fit.json").exists():
        build(par)
    info = read(DEST / "fit.json")
    check(info["signature"] == signature(), "fit")
    for k, sha in info["files"].items():
        check(digest(DEST/k) == sha, k)
    identity = dict(fit=digest(DEST / "fit.json"), parent=digest(prev.DEST / "lock.json"))
    model = Within()
    if not (DEST / "lock.json").exists():
        d = local.prior.source_data()
        result = model.run(d.clean("cal17"), d.Pace())
        with np.load(prev.DEST / "cal17.npz", allow_pickle=False) as f:
            attach(result, f)
        lock(DEST, identity, NAMES, **result)
    cuts = lock(DEST, identity, NAMES)
    np.testing.assert_array_equal(cuts[-len(PARENT):], reference[[prev.NAMES.index(k) for k in PARENT]])
    return model, cuts


def evaluate(model, link):
    parent = dict(lock=digest(prev.DEST / "lock.json"), previous=digest(prev.ref.DST / "evaluation.json"),
                  compact=digest(prev.compact.FOLDER / "evaluation.json"), reference=digest(OUT / "evaluation.json"))
    data = restore(prev.DEST, parent)
    hashes = read(prev.DEST / "evaluation.json")["groups"]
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
        start = time.perf_counter()
        obs = model.run(x, pace)
        seconds = time.perf_counter() - start
        attach(obs, raw)
        groups[tag] = store_group(DEST, obs, raw, tag, link, seconds=seconds, peak=pace.maximum,
                                  pixels=hash_array(x))
        print(tag, len(x), round(seconds, 2), "s", "peak", pace.maximum, flush=True)
    write(DEST / "evaluation.json", dict(link=link, groups=groups))


def main():
    model, cuts = prepare()
    link = dict(lock=digest(DEST / "lock.json"), parent=digest(prev.DEST / "evaluation.json"))
    if not (DEST / "evaluation.json").exists():
        evaluate(model, link)
    summarize(DEST, NAMES, Q, cuts, link, validate)


if __name__ == "__main__":
    main()
