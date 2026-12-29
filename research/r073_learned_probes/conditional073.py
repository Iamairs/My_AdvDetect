"""I. 判别坐标和反射变化之间的条件检验。冻结后仅从前面两次前向的观测重算。"""

import torch
import yaml
from threadpoolctl import threadpool_limits

from fit073 import SEEDS, ORIG, save_torch, clean_fit
from ops073 import OUT, HERE, T, base as b, trunk, tail, mirror
from ordinary073 import get_modules
import measure_h073 as prior
from calibrate073 import CAL, RATES, load
from evaluate073 import groups
from stages071 import cutoff, pack, unpack, stamp
import analyze071 as old

CFG = yaml.safe_load((HERE / "conditional.yaml").read_text(encoding="utf-8"))
DST = OUT / CFG["folder"]
OP = CFG["operations"]
STATES = CFG["coordinates"]
P = CFG["standardization"]
MAIN = CFG["evaluation"]
LOCK = DST / "frozen.json"
TYPES = ("joint", "residual", "change", "independent")
NAMES = [s + "_state" for s in STATES] + [k + "_" + s + "_" + m for k in OP for s in STATES for m in TYPES]
COMPARISONS = {
    MAIN["main"]: [
        MAIN["response_only"],
        MAIN["state_only"],
        MAIN["independence"],
        MAIN["conditional"],
        *MAIN["same_reader"],
        *MAIN["references"],
        "sensor_score_joint",
    ],
    "sensor_score_joint": [
        "score_state",
        "sensor_score_change",
        "sensor_score_independent",
        "sensor_score_residual",
        "mirror_score_joint",
        "pixel_score_joint",
        "mirror_fixed_score_joint",
        "gap",
        "sensor",
        "md",
    ],
}


def signature():
    b.check(prior.fixed() == CFG["parent"], "parent H")
    return {k: b.digest(HERE / k) for k in ("conditional.yaml", "conditional073.py")}


def files(seed):
    return DST / str(seed) / "fit.pt", DST / str(seed) / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def class_centered(x, y):
    mu = torch.stack([x[y == k].mean(0) for k in range(10)])
    return mu, x - mu[y]


def unit(x):
    mu = x.mean(0)
    sd = x.std(0)
    sd = torch.where(sd < P["eps"], 1.0, sd)
    return (x - mu) / sd, mu, sd


def ridge(cov):
    return cov + torch.eye(len(cov), dtype=cov.dtype) * P["ridge"]


def fit_state(x, y):
    # Same standardized features as the archived MD. Retain only the span of discriminant vectors.
    a, mu, sd = unit(x)
    centers, r = class_centered(a, y)
    cov = r.T @ r / (len(y) - 10)
    L = torch.linalg.cholesky(ridge(cov))
    W = torch.linalg.inv(L).T
    basis = torch.linalg.qr(((centers[:-1] - centers[-1]) @ W).T).Q
    score_basis = torch.linalg.qr((torch.eye(10, dtype=x.dtype) - 0.1)[:, :9]).Q
    proj = W @ basis
    torch.testing.assert_close((proj.T @ ridge(cov)) @ proj, torch.eye(9, dtype=x.dtype))
    return dict(mu=mu, std=sd, proj=proj, score=score_basis)


def coordinates(x, z, st):
    return {"class": ((x - st["mu"]) / st["std"]) @ st["proj"], "score": z @ st["score"]}


def normal_block(x, y):
    mu, u = class_centered(x, y)
    scale = (u.square().sum() / ((len(u) - 10) * u.shape[1])).sqrt().clamp_min(P["eps"])
    v = u / scale
    cov = ridge(v.T @ v / (len(y) - 10))
    return dict(mean=mu, rms=scale, inv=torch.cholesky_inverse(torch.linalg.cholesky(cov))), v, cov


def fit(state, delta, y):
    result = {}
    response = {k: normal_block(u, y) for k, u in delta.items()}
    for s, x in state.items():
        a, v, _ = normal_block(x, y)
        result[s] = a
        for name, (part, u, cov) in response.items():
            cross = v.T @ u / (len(y) - 10)
            B = a["inv"] @ cross
            # Conditional Gaussian via the Schur complement. All matrices use within-class scatter.
            conditional = cov - cross.T @ B
            precision = torch.cholesky_inverse(torch.linalg.cholesky(conditional))
            result[name + "_" + s] = dict(response=part, beta=B, inv=precision)
    return result


def sq(x, inv):
    return ((x @ inv) * x).sum(1)


def score(state, delta, pred, stats):
    results = {}
    for s, x in state.items():
        base = stats[s]
        a = (x - base["mean"][pred]) / base["rms"]
        cost = sq(a, base["inv"])
        results[s + "_state"] = cost
        for name, d in delta.items():
            key = name + "_" + s
            model = stats[key]
            m = model["response"]
            change = (d - m["mean"][pred]) / m["rms"]
            res = change - a @ model["beta"]
            u = sq(change, m["inv"])
            v = sq(res, model["inv"])
            results.update(
                {
                    key + "_joint": cost + v,
                    key + "_residual": v,
                    key + "_change": u,
                    key + "_independent": cost + u,
                }
            )
    return results


@torch.no_grad()
def train(seed, net, x, y, pace):
    modules = get_modules(seed)
    obs = []
    for a in x.split(T["batch"]):
        with b.paced(pace):
            features, _, logit = tail(net, trunk(net, a))
            row = dict(x=features, z=logit)
            for k, p in modules.items():
                h = mirror(a, p)
                row[k] = tail(net, trunk(net, h))[0] - features
            obs.append({k: v.cpu().double() for k, v in row.items()})
    d = {k: torch.cat([q[k] for q in obs]) for k in obs[0]}
    x, z = d.pop("x"), d.pop("z")
    y = y.cpu().long()
    st = fit_state(x, y)
    md = torch.load(b.seed_dir(ORIG) / "stats.pt", map_location="cpu", weights_only=True)["md"]
    torch.testing.assert_close(st["mu"], md["mean"], atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(st["std"], md["std"], atol=1e-10, rtol=1e-8)
    return dict(projection=st, stats=fit(coordinates(x, z, st), d, y))


def obs_for(seed, tag, stats):
    p = load(seed, tag)
    h = prior.read_result(seed, tag)
    x = torch.from_numpy(p["signed"]).double()
    z = torch.from_numpy(p["z"]).double()
    state = coordinates(x, z, stats["projection"])
    delta = {k: torch.from_numpy((h if k == "sensor" else p)[k + "_delta"]).double() for k in OP}
    obs = score(state, delta, z.argmax(1), stats["stats"])
    b.check(set(obs) == set(NAMES) and all(torch.isfinite(v).all() for v in obs.values()), "I numeric")
    return {k: v.numpy() for k, v in obs.items()}


def check_cal(seed):
    sp, tp = files(seed)
    lock = b.read(tp)
    b.check(
        lock["fit"] == b.digest(sp) and lock["signature"] == signature() and lock["names"] == NAMES, "I binding"
    )
    for tag in CAL:
        b.check(lock["cal"][tag] == b.digest(record(seed, tag)), "I calibration")
    return lock


def fixed():
    lock = b.read(LOCK)
    for seed in SEEDS:
        check_cal(seed)
        b.check(lock["limits"][str(seed)] == b.digest(files(seed)[1]), "I freeze")
    return b.digest(LOCK)


def meta_for(seed, tag):
    from calibrate073 import observation

    return dict(seed=seed, tag=tag, parent=[b.digest(observation(seed, tag)), b.digest(prior.record(seed, tag))])


def read_result(seed, tag):
    req = meta_for(seed, tag)
    if tag not in CAL:
        req["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), req)


def lock_normals():
    code = signature()
    d = b.source_data()
    x = clean_fit(d)[0]
    y = b.load_clean(d, "fit")[1]
    net = b.checked_model()
    pace = d.Pace()
    for seed in SEEDS:
        sp, tp = files(seed)
        if tp.exists():
            check_cal(seed)
            continue
        b.check(not LOCK.exists(), "no override")
        b.setup(seed)
        stats = train(seed, net, x, y, pace)
        sp.parent.mkdir(parents=True, exist_ok=True)
        save_torch(sp, stats)
        thresholds = {}
        cal = {}
        for tag in CAL:
            v = obs_for(seed, tag, stats)
            pack(record(seed, tag), v, meta_for(seed, tag))
            cal[tag] = b.digest(record(seed, tag))
            for rule, rate in RATES.items():
                thresholds[tag + "_" + rule] = {k: cutoff(z, rate) for k, z in v.items()}
        b.check(signature() == code, "changed")
        b.write(tp, dict(fit=b.digest(sp), signature=code, at=stamp(), cal=cal, limits=thresholds, names=NAMES))
        print("I calibrated", seed, stamp(), pace.maximum, pace.rest, flush=True)
    if not LOCK.exists():
        b.write(LOCK, dict(at=stamp(), limits={str(k): b.digest(files(k)[1]) for k in SEEDS}))
    print("I frozen", fixed(), flush=True)


def evaluate():
    lock = fixed()
    for seed in SEEDS:
        stats = torch.load(files(seed)[0], map_location="cpu", weights_only=True)
        for tag in groups(seed):
            file = record(seed, tag)
            if not file.with_suffix(".json").exists():
                pack(file, obs_for(seed, tag, stats), dict(**meta_for(seed, tag), freeze=lock))
            read_result(seed, tag)
        print("I evaluated", seed, len(groups(seed)), stamp(), flush=True)


def report():
    import numpy as np
    import analyze073 as core

    fixed()
    rows = []
    for seed in SEEDS:
        p = core.panel(seed)
        lm = core.cuts(seed, p)
        more = prior.check_cal(seed)
        for rule, name in core.RULES.items():
            lm[rule].update(more["limits"][name])
        cuts = check_cal(seed)["limits"]
        for tag, v in p.items():
            v.update(prior.read_result(seed, tag))
            v.update(read_result(seed, tag))
        for rule, name in core.RULES.items():
            lm[rule].update(cuts[name])
        for rule, rate in core.SCANNED.items():
            j = -1 - int(rate * len(p["normal"]["ids"]))
            lm[rule].update({k: float(np.sort(p["normal"][k])[j]) for k in [*NAMES, *prior.SCORES]})
        rows.extend(core.detail(seed, p, {r: {k: u[k] for k in NAMES} for r, u in lm.items()}))
        if seed == SEEDS[0]:
            core.save(core.bootstrap(p, lm, COMPARISONS), "i_intervals")
    d = core.save(rows, "i_detail")
    s = core.save(old.summary(d), "i_summary")
    z = s[
        (s.seed == SEEDS[0]) & s.rule.isin(["fixed", "same_fp"]) & s.method.str.contains("sensor|_state|joint")
    ]
    print(
        z[["rule", "method", "auc_direct8", "direct8", "boundary", *old.TRANSFER, *old.CONTROLS, "mistakes"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        b.setup(SEEDS[0])
        lock_normals()
        evaluate()
        report()
