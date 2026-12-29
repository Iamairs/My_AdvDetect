"""J. 正常图及其普通测量重复观测的联合模型，独立冻结后重读既有特征。"""

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

import conditional073 as prev
import ordinary073 as noise
from fit073 import SEEDS, clean_fit, save_torch
from ops073 import HERE, OUT, base as b, trunk, tail, mirror
from calibrate073 import CAL, RATES, load
from score073 import chunks
from evaluate073 import groups
from stages071 import cutoff, pack, unpack, stamp
import analyze071 as old

Q = yaml.safe_load((HERE / "repeat.yaml").read_text(encoding="utf-8"))
DST = OUT / Q["folder"]
OP = Q["operations"]
LOCK = DST / "frozen.json"
SUFFIX = ["", "_independent", "_residual", "_change", "_profile"]
NAMES = ["repeated_state", *[k + "_repeated" + v for k in OP for v in SUFFIX]]
b.check(OP == prev.OP and Q["fit_draws"] == 1, "normal replicas")


def signature():
    b.check(prev.fixed() == Q["parent"], "I frozen")
    return {f: b.digest(HERE / f) for f in ("repeated073.py", "repeat.yaml")}


def files(seed):
    folder = DST / str(seed)
    return folder / "fit.pt", folder / "limits.json"


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def check_cal(seed):
    sp, tp = files(seed)
    m = b.read(tp)
    b.check(m["code"] == signature() and m["fit"] == b.digest(sp) and m["names"] == NAMES, "J binding")
    for tag, sha in m["cal"].items():
        b.check(b.digest(record(seed, tag)) == sha, "J calibration")
    return m


def fixed():
    m = b.read(LOCK)
    for seed in SEEDS:
        check_cal(seed)
        b.check(m["limits"][str(seed)] == b.digest(files(seed)[1]), "J frozen")
    return b.digest(LOCK)


def meta_for(seed, tag):
    from calibrate073 import observation

    m = dict(seed=seed, tag=tag)
    if not tag.startswith("mixed"):
        m["parent"] = [b.digest(observation(seed, tag)), b.digest(prev.prior.record(seed, tag))]
    return m


def read_result(seed, tag):
    meta = meta_for(seed, tag)
    if tag not in CAL and not tag.startswith("mixed"):
        meta["freeze"] = b.digest(LOCK)
    return unpack(record(seed, tag), meta)


def basis(device):
    return torch.linalg.qr((torch.eye(10, dtype=torch.double, device=device) - 0.1)[:, :9]).Q


def fit(x, delta, y):
    b.check(len(y) == 2 * b.S["fit"] and y[: len(y) // 2].equal(y[len(y) // 2 :]), "paired labels")
    model = prev.fit({"score": x}, delta, y)
    a, c = x.chunk(2)
    for k, u in delta.items():
        h = model[k + "_score"]
        before, after = u.chunk(2)
        state_delta = (c - a).mean(0) / model["score"]["rms"]
        response_delta = (after - before).mean(0) / h["response"]["rms"]
        h["shift"] = state_delta
        h["delta"] = response_delta - state_delta @ h["beta"]
    return model


def get_scores(z, deltas, model):
    z = z.double()
    x = z @ basis(z.device)
    labels = z.argmax(1)
    values = prev.score({"score": x}, deltas, labels, model)
    ans = {"repeated_state": values["score_state"]}
    block = model["score"]
    a = (x - block["mean"][labels]) / block["rms"]
    for k, u in deltas.items():
        head = k + "_repeated"
        long = k + "_score"
        for key in SUFFIX[:-1]:
            ans[head + key] = values[long + (key or "_joint")]
        h = model[long]
        r = h["response"]
        res = (u - r["mean"][labels]) / r["rms"] - a @ h["beta"]
        s, d = h["shift"], h["delta"]
        iw = block["inv"] @ s
        jw = h["inv"] @ d
        # Means of the two equally-sized sets are centered at -1/2 and +1/2 of the shift.
        proj = ((a @ iw + res @ jw) / (s @ iw + d @ jw).clamp_min(noise.READ["floor"])).clamp_min(-0.5)
        ans[head + "_profile"] = prev.sq(a - proj[:, None] * s, block["inv"]) + prev.sq(
            res - proj[:, None] * d, h["inv"]
        )
    return ans


@torch.inference_mode()
def measure(x, net, probes, pace):
    rows = []
    for a, n in chunks(x):
        with b.paced(pace):
            start, _, z = tail(net, trunk(net, a))
            v = {k: tail(net, trunk(net, mirror(a, m)))[0] - start for k, m in probes.items()}
            v["z"] = z
            rows.append({k: u[:n].double().cpu() for k, u in v.items()})
    d = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    return d.pop("z"), d


def previous(seed, tag):
    first = load(seed, tag)
    extra = prev.prior.read_result(seed, tag)
    return torch.from_numpy(first["z"]).double(), {
        k: torch.from_numpy((extra if k == "sensor" else first)[k + "_delta"]).double() for k in OP
    }


def mixed(x, salt, sigma):
    gen = torch.Generator(device=x.device).manual_seed(salt)
    h = x.clone()
    a = h[1::2]
    scale = sigma * torch.rand(len(a), 1, 1, 1, generator=gen, device=a.device)
    h[1::2] = noise.noisy(a, scale, gen)
    return h


def numeric(z, delta, model):
    ans = get_scores(z, delta, model)
    b.check(set(ans) == set(NAMES) and all(torch.isfinite(u).all() for u in ans.values()), "J score")
    for k in OP:
        key = k + "_repeated"
        b.check((ans[key + "_profile"] <= ans[key] + 1e-6).all(), "projection")
    return {k: v.numpy() for k, v in ans.items()}


def calibrate():
    code = signature()
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    x = clean_fit(d)[0]
    y = b.load_clean(d, "fit")[1].cpu().long()
    sigma = noise.noise_scale(x)
    rng = torch.Generator(device=b.DEV).manual_seed(noise.MS["fit_seed"])
    noisy = noise.noisy(x, sigma, rng)
    noise_sha = b.hash_array(noisy.cpu().numpy())
    for seed in SEEDS:
        sp, tp = files(seed)
        if tp.exists():
            check_cal(seed)
            continue
        b.check(not LOCK.exists(), "locked")
        b.check(noise_sha == b.read(noise.files(seed)[2])["normal_hash"], "same noisy normal images")
        b.setup(seed)
        probes = noise.get_modules(seed)
        z, delta = measure(torch.cat((x, noisy)), net, probes, pace)
        model = fit(z @ basis("cpu"), delta, y.repeat(2))
        sp.parent.mkdir(exist_ok=True, parents=True)
        save_torch(sp, model)
        cal = {}
        limits = {}
        for i, tag in enumerate(CAL):
            c = b.load_clean(d, tag)[0]
            mix = mixed(c, Q["cal_salt"] + i, sigma)
            for label, data in ((tag, previous(seed, tag)), ("mixed_" + tag, measure(mix, net, probes, pace))):
                obs = numeric(*data, model)
                pack(record(seed, label), obs, meta_for(seed, label))
                cal[label] = b.digest(record(seed, label))
                for rule, rate in RATES.items():
                    limits[label + "_" + rule] = {k: cutoff(v, rate) for k, v in obs.items()}
        b.check(signature() == code, "changed code")
        b.write(
            tp,
            dict(code=code, fit=b.digest(sp), at=stamp(), noise=noise_sha, cal=cal, limits=limits, names=NAMES),
        )
        print("J calibrated", seed, stamp(), pace.maximum, pace.rest, flush=True)
    if not LOCK.exists():
        b.write(LOCK, dict(at=stamp(), limits={str(k): b.digest(files(k)[1]) for k in SEEDS}))
    print("J freeze", fixed(), flush=True)


def evaluate():
    lock = fixed()
    for seed in SEEDS:
        model = torch.load(files(seed)[0], map_location="cpu", weights_only=True)
        for tag in groups(seed):
            path = record(seed, tag)
            if not path.with_suffix(".json").exists():
                pack(path, numeric(*previous(seed, tag), model), dict(**meta_for(seed, tag), freeze=lock))
            read_result(seed, tag)
        print("J measured", seed, stamp(), flush=True)


def report():
    import analyze073 as core

    fixed()
    rows = []
    for seed in SEEDS:
        p = core.panel(seed)
        lm = core.cuts(seed, p)
        for m in (prev, prev.prior):
            for tag, v in p.items():
                v.update(m.read_result(seed, tag))
            meta = m.check_cal(seed)
            for rule, name in core.RULES.items():
                lm[rule].update(meta["limits"][name])
        for tag, v in p.items():
            v.update(read_result(seed, tag))
        limits = check_cal(seed)["limits"]
        for rule, name in core.RULES.items():
            lm[rule].update(limits[name])
        for rule, rate in core.SCANNED.items():
            j = -1 - int(rate * len(p["normal"]["ids"]))
            lm[rule].update(
                {k: float(np.sort(p["normal"][k])[j]) for k in [*NAMES, *prev.NAMES, *prev.prior.SCORES]}
            )
        own = {r: {k: u[k] for k in NAMES} for r, u in lm.items()}
        own.update({("mixed_" + r): limits["mixed_" + n] for r, n in core.RULES.items()})
        rows.extend(core.detail(seed, p, own))
        if seed == SEEDS[0]:
            core.save(core.bootstrap(p, lm, {Q["primary"]: Q["comparisons"]}), "j_intervals")
    detail = core.save(rows, "j_detail")
    summary = core.save(old.summary(detail), "j_summary")
    select = summary[
        (summary.seed == SEEDS[0])
        & summary.rule.isin(["fixed", "same_fp", "mixed_fixed"])
        & summary.method.str.contains("sensor|state|_repeated$")
    ]
    print(
        select[["method", "rule", "auc_direct8", "direct8", *old.TRANSFER, *old.CONTROLS, "mistakes"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        b.setup(SEEDS[0])
        calibrate()
        evaluate()
        report()
