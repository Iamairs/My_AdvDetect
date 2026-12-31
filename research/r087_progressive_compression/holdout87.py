"""Can the codec reconstruct class evidence with the direct head directions withheld?"""
import copy
import time

import yaml

from common87 import (base, np, torch, HERE, OUT, T, DIMS, W, Codec, check, read, digest, write, save,
                      coordinates)
from calibrate87 import frozen
from score87 import support, SCORES
from checks87 import bind, lock, store_group, summarize, FIELDS


Q = yaml.safe_load((HERE / "holdout.yaml").read_text(encoding="utf-8"))
DEST = OUT / Q["output"]
MODELS = Q["input_variants"]
COMPARE = ["ordered_logits", "ordered_gap", "ordered_feature", "margin", "md_signed"]
NAMES = [v+"_"+k for v in MODELS for k in ("logits", "gap", "feature", "logits_8", "logits_256")]
NAMES += ["linear_logits", "linear_gap", *COMPARE]


def remove(x, q):
    return x - (x @ q) @ q.T


def bases(par):
    proj = par["projection"]
    u, s, _ = np.linalg.svd(proj, full_matrices=False)
    r = Q["rank"]
    check(s[r] < 1e-10 and s[r-1] > 1e-6, "classification rank")
    rnd, _ = np.linalg.qr(np.random.default_rng(Q["random_seed"]).normal(size=(W, r)))
    q = u[:, :r]
    np.testing.assert_allclose(remove(proj.T, q), 0., atol=1e-13)
    return {"blind": q, "random": rnd}


def train(name, fit, dev, q):
    torch.manual_seed(T["seed"])
    net = Codec()
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["min_lr"])
    y, x, target, context = (torch.as_tensor(a, dtype=torch.float32)
                             for a in (fit, remove(fit, q), dev, remove(dev, q)))
    history, best = [], float("inf")
    for epoch in range(1, T["epochs"]+1):
        total = 0.
        for ii in torch.randperm(len(x)).split(T["batch"]):
            opt.zero_grad(set_to_none=True)
            cost = (net(x[ii]) - y[ii, None]).square().mean((0, 2)).mean()
            cost.backward()
            opt.step()
            total += float(cost.detach()) * len(ii)
        with torch.no_grad():
            val = float((net(context) - target[:, None]).square().mean((0, 2)).mean())
        history.append(dict(name=name, epoch=epoch, fit=total / len(x), dev=val))
        if val < best:
            best, selected, state = val, dict(epoch=epoch, mse=val), copy.deepcopy(net.state_dict())
        sched.step()
    torch.save(state, DEST / (name+".pt"))
    print("dev", name, selected, flush=True)
    return history, selected


def fit_models(par, data):
    path = DEST / "fit.json"
    spec = bind("holdout87.py", "holdout.yaml")
    if not path.exists():
        DEST.mkdir(exist_ok=True)
        torch.use_deterministic_algorithms(True)
        x, y = [coordinates(data[k]["deep"], par) for k in ("fit", "dev")]
        q = bases(par)
        history, chosen = [], {}
        for name in MODELS:
            start = time.perf_counter()
            rows, chosen[name] = train(name, x, y, q[name])
            chosen[name]["seconds"] = time.perf_counter()-start
            history.extend(rows)
        a = remove(x, q["blind"])
        centered = (par["weight"] - par["weight"].mean(0)).T
        q["ridge"] = np.linalg.solve(a.T @ a + Q["linear_ridge"]*np.eye(W),
                                     a.T @ (x @ centered * par["scale"]))
        np.savez_compressed(DEST / "params.npz", **q)
        save(DEST / "training.csv", history)
        files = ["params.npz", "training.csv", *(k+".pt" for k in MODELS)]
        write(path, dict(spec=spec, files={k: digest(DEST / k) for k in files}, chosen=chosen))
    rec = read(path)
    check(rec["spec"] == spec, "fit code")
    for k, sha in rec["files"].items():
        check(digest(DEST/k) == sha, k)
    nets = {}
    for name in MODELS:
        m = Codec()
        m.load_state_dict(torch.load(DEST/(name+".pt"), map_location="cpu", weights_only=True))
        nets[name] = m.eval().requires_grad_(False).double()
    with np.load(DEST / "params.npz", allow_pickle=False) as f:
        return nets, dict(f)


@torch.no_grad()
def outputs(nets, q, par, deep):
    x = coordinates(deep, par)
    w, b = par["weight"].T, par["bias"]
    z = deep.astype(float) @ w + b
    raw = {"original": z.argmax(1)}
    center = par["center"] @ w + b
    truth = support(z[:, None], raw["original"])
    for name in (*MODELS, "linear"):
        a = remove(x, q["blind" if name == "linear" else name])
        if name == "linear":
            pred = (a @ q["ridge"] + center)[:, None]
        else:
            rec = torch.cat([nets[name](t) for t in torch.from_numpy(a).split(T["batch"])]).numpy()
            pred = (rec * par["scale"]) @ w + center
            raw[name+"_feature"] = ((x[:, None]-rec)**2).mean(2)
        if name == "blind":
            t = (a * par["scale"]) @ w
            np.testing.assert_allclose(t - t.mean(1, keepdims=True), 0., atol=1e-11)
        raw[name+"_logits"] = (pred - z[:, None]).var(2)
        raw[name+"_gap"] = (truth - support(pred, raw["original"]))**2
        raw[name+"_pred"] = pred.argmax(2)
    return raw


def attach(terms, units, prior, pred):
    np.testing.assert_array_equal(terms.pop("original"), pred)
    vals = {}
    for key, unit in units.items():
        t = terms[key] / unit
        vals[key] = t.mean(1)
        if key in ("blind_logits", "random_logits"):
            vals[key+"_8"], vals[key+"_256"] = t[:, 0], t[:, -1]
    for k in COMPARE:
        vals[k] = prior[:, SCORES.index(k)]
    check(set(vals) == set(NAMES), "methods")
    terms["values"] = np.column_stack([vals[k] for k in NAMES])
    return terms


def prepare():
    (_, par, _), _ = frozen()
    data, _, scenes = base.prev.normal_sets()
    np.testing.assert_array_equal(scenes, par["source_scenes"])
    nets, q = fit_models(par, data)
    args = nets, q, par
    dev = outputs(*args, data["dev"]["deep"])
    units = {k: v.mean(0) for k, v in dev.items() if k != "original" and not k.endswith("_pred")}
    np.testing.assert_array_equal(dev["original"], data["dev"]["pred"])
    key = dict(fit=digest(DEST / "fit.json"), original=digest(OUT / "lock.json"))
    if not (DEST / "lock.json").exists():
        cal = data["cal17"]
        raw = outputs(*args, cal["deep"])
        with np.load(OUT / "source.npz", allow_pickle=False) as src:
            attach(raw, units, src["cal17_values"], cal["pred"])
        cal_data = {"unit_"+k: v for k, v in units.items()}
        lock(DEST, key, NAMES, **raw, **cal_data, pred=cal["pred"])
    t = lock(DEST, key, NAMES)
    with np.load(DEST / "cal17.npz", allow_pickle=False) as src:
        for k, val in units.items():
            np.testing.assert_array_equal(src["unit_"+k], val)
        for k in (*MODELS, "linear"):
            print(k, "cal preserved", (src[k+"_pred"] == src["pred"][:, None]).sum(0), flush=True)
    return args, units, t


def evaluate(args, units, link):
    from evaluate83 import select, validate, DIRECT
    from evaluate84 import transferred
    from report87 import collect
    registry = base.old.OUT / "evaluation.json"
    check(digest(registry) == base.prev.P["reference"], "registry")
    ref = read(registry)["groups"]
    packs = collect()[0]
    inv = base.archive.inventory()
    head = base.archive.load("head", inv)
    normal = base.prev.archived("normal", inv, head, evaluation=True)
    groups = {}
    (DEST / "scores").mkdir(exist_ok=True)

    def process(tag, x):
        validate(tag, x, normal, ref, head, args[-1])
        for field in FIELDS:
            np.testing.assert_array_equal(x[field], packs[tag][field])
        terms = outputs(*args, x["deep"])
        attach(terms, units, packs[tag]["values"], x["pred"])
        groups[tag] = store_group(DEST, terms, x, tag, link)
        print(tag, len(x["pred"]), "8 kept",
              (terms["blind_pred"][:, 0] == x["pred"]).sum(), flush=True)

    for tag in ("normal", "external", *base.CONTROLS, *DIRECT):
        process(tag, select(tag, inv, head, ref))
    for tag, rows in transferred():
        process(tag, rows)
    check(set(groups) == set(packs), "scope")
    write(DEST / "evaluation.json", dict(link=link, groups=groups))


def main():
    args, units, cuts = prepare()
    link = dict(lock=digest(DEST / "lock.json"), previous=digest(OUT / "evaluation.json"))
    if not (DEST / "evaluation.json").exists():
        evaluate(args, units, link)

    def verify(x):
        for k, u in units.items():
            np.testing.assert_allclose((x[k] / u).mean(1), x["values"][:, NAMES.index(k)])

    summarize(DEST, NAMES, Q, cuts, link, verify)


if __name__ == "__main__":
    main()
