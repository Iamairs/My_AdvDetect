"""用老输入原样复算检测，另以未用于阈值或拟合的普通扰动做配对解释。"""

import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import panels073 as panel
from panels073 import b, old, SEEDS, ORIG, CHECKS, save, REPORT
from score073 import chunks
from evaluate073 import groups, prepare
from single073 import Detector, OPTIONS
import pairs073 as contrast
import orient073 as direction
import measure_g073 as energy
import measure_h073 as ordinary
import conditional073 as conditional
import repeated073 as repeated
import measure_k073 as rank
from stages071 import prepared, stamp, input_for, predictions, is_attack, pack, unpack
from score071 import original
from base057 import source, load_group
from capture056 import noise_group


def stats(module, seed):
    return torch.load(module.files(seed)[0], map_location="cpu", weights_only=True)


class Replay:
    def __init__(self, net, seed):
        self.seed = seed
        self.net = net
        self.core = prepare(seed, net)
        self.pair = contrast.Pairs(seed, net)
        self.sign = torch.load(direction.paths(seed)[0], map_location="cpu", weights_only=True)
        self.G = energy.modules(seed)
        self.random = energy.random_axis(b.DEV)
        self.H = ordinary.get_modules(seed)
        self.noise = ordinary.load_stats(seed)
        self.I = stats(conditional, seed)
        self.J = stats(repeated, seed)
        self.K = rank.get_modules(seed)
        self.pit = stats(rank, seed)
        self.previous = prepared(net, ORIG)
        self.one = {k: Detector(method=k, seed=seed, net=net) for k in OPTIONS}

    @torch.inference_mode()
    def batch(self, x, all_methods):
        net = self.net
        h = ordinary.all_scores(x, net, self.H, self.noise)
        raw = original(net, x)
        historical = self.previous.proj(x, raw)
        references = self.previous.references(x, raw)
        if all_methods:
            v = self.core.scores(x)
            v.update(self.pair.scores(x))
            g = energy.batch(x, net, self.G, self.random)
            v.update({k: t for k, t in g.items() if k != "z"})
        else:
            v = self.core.scores(x, ["old", "old_random", "old_roll", "mirror", "pixel", "mirror_fixed"])
        candidate = rank.scores(x, net, self.K)
        v.update(h)
        v.update(candidate)
        v.update(
            dict(
                invariant=v["old_map"],
                invariant_shuffled=v["old_roll_map"],
                invariant_random=v["old_random_map"],
                proj=historical["proj"],
            )
        )
        v.update({k: references[k] for k in ("md", "gap", "jpeg", "regression")})
        out = {k: t.cpu().numpy() for k, t in v.items()}

        def values(k):
            return torch.from_numpy(out[k]).double()

        a, z = values("signed"), values("z")
        r = {k: values(k + "_delta") for k in conditional.OP}
        state = conditional.coordinates(a, z, self.I["projection"])
        extra = conditional.score(state, r, z.argmax(1), self.I["stats"])
        if all_methods:
            extra.update(direction.scores(a, r, self.sign))
        out.update({k: t.numpy() for k, t in extra.items()})
        out.update(repeated.numeric(z, r, self.J))
        out.update(rank.join(out, self.pit))
        return out

    def collect(self, x, pace, all_methods=False):
        parts = []
        names = CHECKS["noise"]["controls"]
        for a, n in chunks(x):
            with b.paced(pace):
                obs = self.batch(a, all_methods)
                keys = obs.keys() if all_methods else [*names, "z", "pred"]
                parts.append({k: obs[k][:n].copy() for k in keys})
        return {k: np.concatenate([row[k] for row in parts]) for k in parts[0]}


def eligible(tag, p, net, d, normal, pace):
    from calibrate073 import verify_pixels

    x, m, side = input_for(d, normal, tag)
    b.check(side == b.read(old.path(ORIG, tag).with_suffix(".json"))["inputs"], tag)
    pred = predictions(net, x, pace)
    choose = np.ones(len(x), bool)
    if is_attack(tag):
        idx = np.searchsorted(p["normal"]["ids"], m["ids"])
        np.testing.assert_array_equal(p["normal"]["ids"][idx], m["ids"])
        choose = m["archived"] & (pred != m["label"]) & (p["normal"]["pred"][idx] == m["label"])
        if tag in old.STORAGE:
            choose &= np.isin(m["ids"], p[tag.split("__")[1]]["ids"])
    for name in ("ids", "label", "scene"):
        np.testing.assert_array_equal(m[name][choose], p[tag][name])
    np.testing.assert_array_equal(pred[choose], p[tag]["pred"])
    verify_pixels(tag, x[choose])
    return x[choose], len(x)


def replay(net, pace, d, normal, seed, reference):
    rows = []
    p, cuts = panel.panel(seed, reference)
    scorer = Replay(net, seed)
    start = time.monotonic()
    for tag in groups(seed):
        x, n = eligible(tag, p, net, d, normal, pace)
        idx = np.linspace(0, len(x) - 1, CHECKS["replay_first"], dtype=int)
        # Score the original aligned blocks and also the same four rows grouped differently.
        from ops073 import T

        size = T["batch"]
        starts, inverse = np.unique((idx // size) * size, return_inverse=True)
        original = np.concatenate([x[a : a + size] for a in starts])
        inputs = scorer.collect(original, pace, True)
        obs = {k: a[inverse * size + (idx % size)] for k, a in inputs.items()}
        shuffled = scorer.collect(x[idx], pace, True)
        difference = 0.0
        q = p[tag]
        np.testing.assert_array_equal(obs["pred"], q["pred"][idx])
        error = 0.0
        for k, limit in cuts["fixed"].items():
            a, c = q[k][idx], obs[k]
            np.testing.assert_allclose(c, a, rtol=1e-5, atol=3e-7, err_msg=tag + "/" + k)
            error = max(error, float(np.abs(c - a).max()))
            np.testing.assert_allclose(shuffled[k], a, rtol=5e-4, atol=1e-5, err_msg=tag + "/" + k)
            np.testing.assert_array_equal(shuffled[k] > limit, a > limit, err_msg=k)
            difference = max(difference, float(np.abs(shuffled[k] - a).max()))
            np.testing.assert_array_equal(c > limit, a > limit, err_msg=k)
        single = {}
        for name, model in scorer.one.items():
            with b.paced(pace):
                one = model(x[idx[0]])
            v = q[name][idx[0]]
            b.check(one["alarm"] == bool(v > cuts["fixed"][name]), ("single decision", tag, name))
            b.check(one["prediction"] == q["pred"][idx[0]], ("single class", tag, name))
            np.testing.assert_allclose(v, one["score"], atol=1e-6, rtol=5e-4, err_msg=name)
            single[name] = abs(v - one["score"]) / max(abs(v), 1e-10)
        rows.append(
            dict(
                seed=seed,
                group=tag,
                n=n,
                retained=len(x),
                rechecked=len(idx),
                scores=len(cuts["fixed"]),
                max_abs_batch=error,
                max_abs_regrouped=difference,
                n_single=len(single),
                max_rel_single=max(single.values()),
            )
        )
        print("replayed", seed, tag, n, len(x), error, round(max(single.values()), 7), pace.maximum, flush=True)
    print("seconds", seed, time.monotonic() - start, "cool", pace.rest, flush=True)
    return rows


def ordinary_pairs(net, pace, d, normal, ref):
    seed = SEEDS[0]
    p, limits = panel.panel(seed, ref)
    scorer = Replay(net, seed)
    measurements = {}
    rows = []
    for t in CHECKS["noise"]["matched"]:
        file = REPORT / "noise" / (t + ".npz")
        x, u = load_group(d, normal, t)
        use = np.isin(u["ids"], p["normal"]["ids"])
        ids = u["ids"][use]
        meta = dict(
            seed=seed,
            tag=t,
            pixels=b.hash_array(x[use]),
            ids=b.hash_array(ids),
            code=b.digest(__file__),
            identity=panel.locks(),
        )
        if not file.with_suffix(".json").exists():
            vals = scorer.collect(x[use], pace)
            pack(file, dict(**vals, ids=ids), meta)
        values = unpack(file, meta)
        if t == "noise_8":
            np.testing.assert_array_equal(values["ids"], p[t]["ids"])
            for k in CHECKS["noise"]["controls"]:
                np.testing.assert_allclose(values[k], p[t][k], rtol=1e-5, atol=1e-7, err_msg=k)
        measurements[t] = values
        print("noise", stamp(), t, len(ids), pace.maximum, pace.rest, flush=True)
    for tag in CHECKS["noise"]["direct"]:
        q = p[tag]
        noise_id = noise_group(tag)
        u = measurements[noise_id]
        common, left, right = np.intersect1d(q["ids"], u["ids"], return_indices=True)
        b.check(len(common) == len(q["ids"]), "all matched")
        base = np.searchsorted(p["normal"]["ids"], common)
        np.testing.assert_array_equal(common, p["normal"]["ids"][base])
        for rule in ("fixed", "source", "same_fp"):
            for k in CHECKS["noise"]["controls"]:
                t = limits[rule][k]
                x, y = q[k][left], u[k][right]
                clean = p["normal"][k][base] > t
                a, c = x > t, y > t
                rows.append(
                    dict(
                        group=tag,
                        ordinary=noise_id,
                        rule=rule,
                        method=k,
                        n=len(a),
                        clean=int(clean.sum()),
                        adv=int(a.sum()),
                        noise=int(c.sum()),
                        only_adv=int((a & ~c).sum()),
                        only_noise=int((c & ~a).sum()),
                        new_adv=int((a & ~clean).sum()),
                        new_noise=int((c & ~clean).sum()),
                        above=int((x > y).sum()),
                        matched_auc=old.auc(x, y),
                        ordinary_misclassified=int((u["pred"][right] != q["label"][left]).sum()),
                    )
                )
    save(rows, "matched_noise")


def main(mode):
    b.setup(SEEDS[0])
    locks = panel.locks()
    ref = old.available(ORIG, False)
    net = b.checked_model()
    d = source()
    pace = d.Pace()
    normal = d.clean("normal")
    if mode in ("noise", "both"):
        ordinary_pairs(net, pace, d, normal, ref)
    if mode in ("replay", "both"):
        all_rows = []
        for seed in SEEDS:
            all_rows.extend(replay(net, pace, d, normal, seed, ref))
        v = save(all_rows, "replay")
        print(v[["n", "retained", "rechecked", "n_single"]].sum(), flush=True)
    b.check(locks == panel.locks(), "unchanged")
    print("done", stamp(), pace.maximum, pace.rest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["noise", "replay", "both"])
    with threadpool_limits(3):
        main(parser.parse_args().mode)
