"""复用固定样本。成功条件、标签与正常对应图都不进入 Reader。"""

import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ops073 import T, base as b
from fit073 import ORIG, SEEDS
from score073 import Reader
from calibrate073 import files, frozen, observation, verify_pixels, verify_reference, load
from stages071 import pack, stamp, tags, input_for
import analyze071 as old


def groups(seed):
    return tags() if seed == SEEDS[0] else T["repeat_groups"]


def matched(d, normal, tag, p):
    x, v, side = input_for(d, normal, tag)
    b.check(side == b.read(old.path(ORIG, tag).with_suffix(".json"))["inputs"], (tag, "source"))
    keep = np.isin(v["ids"], p["ids"])
    for field, values in v.items():
        np.testing.assert_array_equal(values[keep], p[field], err_msg=tag + " " + field)
    x = np.ascontiguousarray(x[keep])
    return x, verify_pixels(tag, x)


def prepare(seed, net):
    b.setup(seed)
    reader = Reader(seed, net)
    reader.stats = torch.load(files(seed)[0], map_location=b.DEV, weights_only=True)
    return reader


def run(selected):
    lock = frozen()
    from base057 import source

    d = source()
    normal = d.clean("normal")
    ref = old.available(ORIG, False)
    net = b.checked_model()
    pace = d.Pace()
    print("locked evaluation", stamp(), lock, flush=True)
    for seed in selected:
        reader = prepare(seed, net)
        for tag in groups(seed):
            file = observation(seed, tag)
            p = ref[tag]
            if file.with_suffix(".json").exists():
                verify_reference(tag, load(seed, tag), p)
                print("verified", seed, tag, flush=True)
                continue
            tick = time.monotonic()
            x, meta = matched(d, normal, tag, p)
            obs = reader.process(x, pace)
            verify_reference(tag, obs, p)
            elapsed = round(time.monotonic() - tick, 2)
            pack(
                file,
                obs,
                dict(
                    **meta,
                    seed=seed,
                    freeze=lock,
                    n=len(x),
                    peak=pace.maximum,
                    script=b.digest(__file__),
                    seconds=elapsed,
                ),
            )
            print(
                stamp(),
                seed,
                tag,
                len(x),
                "seconds",
                elapsed,
                "peak",
                pace.maximum,
                "rest",
                round(pace.rest, 2),
                flush=True,
            )
    b.check(lock == frozen(), "changed during evaluation")
    print("finished", stamp(), "peak", pace.maximum, "rest", pace.rest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    with threadpool_limits(3):
        run(parser.parse_args().seed)
