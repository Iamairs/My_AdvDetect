"""先固定对比学习和互补分组读数，再重放相同图。每组只接收一张原始图。"""

import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from contrast073 import DST, H, U, V, ready, model_for, apply_bias, signature
from ops073 import HERE, base as b, trunk, tail
from fit073 import SEEDS, ORIG
from calibrate073 import CAL, RATES, load, verify_pixels
from evaluate073 import groups, matched
from score073 import chunks
from probes071 import mask_proj, polytope
from stages071 import pack, unpack, cutoff, stamp
import analyze071 as old

LOCK = DST / "frozen.json"


def allowed():
    states = [ready(seed) for seed in SEEDS]
    active = all(v["active"] for v in states)

    def pick(names):
        return [k for k in names if active or not k.startswith("paired")]

    single, joint = pick(V["fixed"]), pick(V["joint_models"])
    names = [*pick(["paired", "paired_move", "paired_shift"])]
    for k in joint:
        names.extend([k + "_joint", k + "_spread"])
    return single, joint, names


def record(seed, tag):
    return DST / str(seed) / "observations" / (tag + ".npz")


def limits(seed):
    return DST / str(seed) / "limits.json"


def identity(seed):
    return dict(
        seed=seed,
        weights=ready(seed)["sha"],
        code={**signature(), "pairs073.py": b.digest(HERE / "pairs073.py")},
    )


def masks(device):
    generator = torch.Generator(device=device).manual_seed(U["seed"])
    cell = torch.randint(2, (U["halves"], 1, 64, 64), generator=generator, device=device)
    return F.interpolate(cell.float(), scale_factor=2, mode="nearest").bool()


def run_one(net, x):
    return tail(net, trunk(net, x))


class Pairs:
    def __init__(self, seed, net):
        self.net = net
        self.single, self.joint, self.names = allowed()
        self.models = {k: model_for(seed, k) for k in self.single if k != "paired_shift"}
        self.g = masks(b.DEV)

    def scores(self, x):
        signed, _, z = run_one(self.net, x)
        info = dict(z=z)
        mask = mask_proj(x.device, H["parity"])
        geo = polytope(x, mask)
        paired_bias = None
        for k in self.single:
            if k == "paired_shift":
                b.check(paired_bias is not None, "paired anchor")
                bias = paired_bias.roll(tuple(U["shift"]), (-2, -1))
            else:
                model = self.models[k]
                bias = model(geo[0]) if model is not None else torch.zeros_like(geo[3])
                if k == "paired":
                    paired_bias = bias
            changed = apply_bias(x, geo, mask, bias)
            a, _, q = run_one(self.net, changed)
            r = a - signed
            full = r.square().mean(1)
            info[k] = full
            if k == "paired":
                info[k + "_move"] = (changed - x).square().flatten(1).mean(1)
                info[k + "_delta"] = r
                info[k + "_after"] = q.argmax(1, keepdim=True)
            if k not in self.joint:
                continue
            # The predicted centre is the same for both halves and for the full reflection.
            first = torch.where(self.g[None], changed[:, None], x[:, None])
            last = torch.where(self.g[None], x[:, None], changed[:, None])
            views = torch.cat([first, last], 1).flatten(0, 1)
            all_outputs = torch.cat([run_one(self.net, u)[0] for u in views.split(U["batch"])])
            left, right = all_outputs.view(len(x), 2, U["halves"], -1).unbind(1)
            spread = (left - right).square().mean((1, 2))
            error = (left + right - a[:, None] - signed[:, None]).square().mean((1, 2))
            info[k + "_spread"] = spread
            info[k + "_joint"] = (full + U["eps"]).log() - (spread + U["eps"]).log()
            info[k + "_error"] = error
        return info

    @torch.inference_mode()
    def process(self, x, pace):
        blocks = []
        for a, n in chunks(x):
            with b.paced(pace):
                obs = self.scores(a)
                blocks.append({k: v[:n].cpu().numpy() for k, v in obs.items()})
        rows = {k: np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
        b.check(all(len(v) == len(x) and np.isfinite(v).all() for v in rows.values()), "new scores")
        return rows


def verify(seed, tag, obs):
    ref = load(seed, tag)
    for k in ("z", "pixel", "mirror", "mirror_fixed"):
        np.testing.assert_array_equal(obs[k], ref[k], err_msg=tag + " " + k)


def check_cal(seed):
    lock = b.read(limits(seed))
    b.check(lock["binding"] == identity(seed) and lock["names"] == allowed()[2], "contrast lock mismatch")
    for tag in CAL:
        b.check(lock["cal"][tag] == b.digest(record(seed, tag)), tag)
    return lock


def fixed():
    lock = b.read(LOCK)
    for seed in SEEDS:
        b.check(lock["limits"][str(seed)] == b.digest(limits(seed)), "all calibrations")
        check_cal(seed)
    return b.digest(LOCK)


def read_pair(seed, tag):
    file = record(seed, tag)
    meta = b.read(file.with_suffix(".json"))
    b.check(
        meta["seed"] == seed and meta["tag"] == tag and meta["reference"] == b.digest(old.path(ORIG, tag)), tag
    )
    if tag not in CAL:
        b.check(meta["freeze"] == b.digest(LOCK), "new evaluation")
    else:
        b.check(meta["sha256"] == b.read(limits(seed))["cal"][tag], "new calibration")
    obs = unpack(file)
    verify(seed, tag, obs)
    return obs


def calibrate():
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    for seed in SEEDS:
        if limits(seed).exists():
            check_cal(seed)
            continue
        b.check(not LOCK.exists(), "do not overwrite")
        b.setup(seed)
        block = Pairs(seed, net)
        binding = identity(seed)
        targets = {}
        artifacts = {}
        for tag in CAL:
            x = b.load_clean(d, tag)[0]
            meta = verify_pixels(tag, x.cpu().numpy())
            obs = block.process(x, pace)
            verify(seed, tag, obs)
            for rule, prob in RATES.items():
                targets[tag + "_" + rule] = {k: cutoff(obs[k], prob) for k in block.names}
            file = record(seed, tag)
            pack(file, obs, dict(**meta, seed=seed, binding=binding))
            artifacts[tag] = b.digest(file)
            print("cal", seed, tag, stamp(), pace.maximum, pace.rest, flush=True)
        b.check(binding == identity(seed), "file edit")
        b.write(
            limits(seed), dict(binding=binding, cal=artifacts, limits=targets, names=block.names, at=stamp())
        )
        check_cal(seed)
    if not LOCK.exists():
        b.write(
            LOCK,
            dict(
                at=stamp(),
                limits={str(seed): b.digest(limits(seed)) for seed in SEEDS},
                names=allowed()[2],
                peak=pace.maximum,
                rest=pace.rest,
            ),
        )
    print("locked", fixed(), flush=True)


def evaluate():
    lock = fixed()
    print("evaluating", lock, flush=True)
    from base057 import source

    d = source()
    normal = d.clean("normal")
    net = b.checked_model()
    pace = d.Pace()
    parent = old.available(ORIG, False)
    for seed in SEEDS:
        b.setup(seed)
        block = Pairs(seed, net)
        for tag in groups(seed):
            file = record(seed, tag)
            if file.with_suffix(".json").exists():
                read_pair(seed, tag)
                print("verified", seed, tag, flush=True)
                continue
            start = time.monotonic()
            x, meta = matched(d, normal, tag, parent[tag])
            obs = block.process(x, pace)
            verify(seed, tag, obs)
            seconds = round(time.monotonic() - start, 2)
            pack(file, obs, dict(**meta, seed=seed, n=len(x), freeze=lock, seconds=seconds, peak=pace.maximum))
            print(stamp(), seed, tag, len(x), seconds, pace.maximum, round(pace.rest, 2), flush=True)
    b.check(lock == fixed(), "freeze")
    print("complete", stamp(), pace.rest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["calibrate", "evaluate", "both"])
    args = parser.parse_args()
    with threadpool_limits(3):
        b.setup(SEEDS[0])
        if args.mode in ("calibrate", "both"):
            calibrate()
        if args.mode in ("evaluate", "both"):
            evaluate()
