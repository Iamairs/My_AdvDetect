"""只读取正常图，固定两种子所有分数及阈值。"""

import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ops073 import OUT, HERE, E, base as b
from fit073 import ORIG, SEEDS, clean_fit, fitted, save_torch
from score073 import NAMES, Reader
from stages071 import pack, unpack, stamp, cutoff
import analyze071 as old

CAL = ("cal", "cal17")
RATES = dict(zip(("main", "strict"), E["targets"], strict=True))
FROZEN = OUT / "frozen.json"


def files(seed):
    b.check(seed in SEEDS, "seed")
    folder = OUT / str(seed)
    return folder / "moments.pt", folder / "limits.json"


def observation(seed, tag):
    return OUT / str(seed) / "observations" / (tag + ".npz")


def binding(seed):
    return dict(
        training=fitted(seed), scores={f: b.digest(HERE / f) for f in ("score073.py", "calibrate073.py")}
    )


def verify_reference(tag, obs, ref):
    for k in ("z", "pred"):
        np.testing.assert_array_equal(obs[k], ref[k], err_msg=tag)
    for key, before in (
        ("old", "invariant"),
        ("old_random", "invariant_random"),
        ("old_roll", "invariant_shuffled"),
    ):
        np.testing.assert_allclose(obs[key + "_map"], ref[before], rtol=2e-5, atol=1e-9, err_msg=tag)
    for key in ("turn_random", "turn_roll"):
        np.testing.assert_allclose(obs[key + "_move"], obs["turn_move"], rtol=1e-5, atol=1e-9, err_msg=tag)


def locked(seed):
    sp, tp = files(seed)
    lock = b.read(tp)
    b.check(lock["binding"] == binding(seed) and lock["stats"] == b.digest(sp), "changed training or readout")
    b.check(lock["names"] == NAMES, "score inventory")
    for tag in CAL:
        b.check(lock["cal"][tag] == b.digest(observation(seed, tag)), tag)
    return lock


def frozen():
    state = b.read(FROZEN)
    for seed in SEEDS:
        locked(seed)
        b.check(state["locks"][str(seed)] == b.digest(files(seed)[1]), "all thresholds must be frozen")
    return b.digest(FROZEN)


def verify_pixels(tag, images):
    ref = b.read(old.path(ORIG, tag).with_suffix(".json"))
    actual = b.hash_array(images)
    b.check(actual == ref["pixels"], (tag, "pixels"))
    return dict(tag=tag, pixels=actual, reference=ref["sha256"])


def load(seed, tag):
    path = observation(seed, tag)
    m = b.read(path.with_suffix(".json"))
    ref = old.path(ORIG, tag)
    b.check(m["tag"] == tag and m["reference"] == b.digest(ref), "archive identity")
    b.check(m["pixels"] == b.read(ref.with_suffix(".json"))["pixels"], tag)
    if tag in CAL:
        b.check(m["sha256"] == b.read(files(seed)[1])["cal"][tag], "calibration")
    else:
        b.check(m["freeze"] == b.digest(FROZEN), tag)
    return unpack(path)


def one(seed, d, net, pace):
    sp, tp = files(seed)
    if tp.exists():
        locked(seed)
        print("verified", seed, flush=True)
        return
    b.check(not FROZEN.exists(), "do not overwrite")
    b.setup(seed)
    identity = binding(seed)
    reader = Reader(seed, net)
    fit = clean_fit(d)[0]
    start = time.monotonic()
    stats = reader.fit(fit, pace)
    save_torch(sp, stats)
    print(
        "fitted", seed, "normal", len(fit), len(stats), "seconds", round(time.monotonic() - start, 1), flush=True
    )
    artifacts = {}
    limits = {}
    for tag in CAL:
        x, y = b.load_clean(d, tag)
        info = verify_pixels(tag, x.cpu().numpy())
        ref = old.load(ORIG, tag)
        np.testing.assert_array_equal(y.cpu().numpy(), ref["label"])
        np.testing.assert_array_equal(b.split(d)[tag], ref["ids"])
        obs = reader.process(x, pace)
        verify_reference(tag, obs, ref)
        for rule, rate in RATES.items():
            limits[tag + "_" + rule] = {k: cutoff(obs[k], rate) for k in NAMES}
        file = observation(seed, tag)
        pack(file, obs, dict(**info, binding=identity, n=len(x)))
        artifacts[tag] = b.digest(file)
        print(
            seed, tag, len(x), stamp(), len(NAMES), "peak", pace.maximum, "rest", round(pace.rest, 1), flush=True
        )
    b.check(identity == binding(seed), "concurrent edit")
    b.write(
        tp, dict(binding=identity, stats=b.digest(sp), cal=artifacts, limits=limits, names=NAMES, at=stamp())
    )
    locked(seed)


def main():
    b.setup(SEEDS[0])
    start = stamp()
    d = b.source_data()
    net = b.checked_model()
    pace = d.Pace()
    for seed in SEEDS:
        one(seed, d, net, pace)
    if not FROZEN.exists():
        b.write(
            FROZEN,
            dict(
                start=start,
                at=stamp(),
                locks={str(s): b.digest(files(s)[1]) for s in SEEDS},
                peak=pace.maximum,
                rest=pace.rest,
                device=torch.cuda.get_device_name(),
            ),
        )
    print("frozen", frozen(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
