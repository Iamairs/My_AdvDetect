"""补充正常图均匀选库和 1° 到 4° 的小缺口。原打分和阈值保持原样。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

import study072 as s
from study072 import f, G, Rule, Bank, OUT, digest, check, read, write, stamp

BASE = OUT / "spacing"
FILE = Path(__file__).with_name("spacing.yaml")
OPT = yaml.safe_load(FILE.read_text(encoding="utf-8"))
FROZEN = BASE / "frozen.json"
CAL = BASE / "calibration.npz"
STAMP = BASE / "scored.json"


def allocate(y, az, n, seed):
    # Exact per-class quotas of the paired random draw. The selected rows are an independent assignment.
    quota = np.bincount(y[s.subset(y, n, seed)], minlength=s.NCLASS)
    rng = np.random.default_rng([seed, OPT["phase_stream"]])
    selected = []
    for c, k in enumerate(quota):
        idx = np.flatnonzero(y == c)
        targets = (np.arange(k) + rng.random()) * (360 / k)
        err = s.circular(targets[:, None], az[idx][None, :])
        slots, chosen = linear_sum_assignment(err**2)
        check(len(slots) == k, "matching")
        selected.extend(idx[chosen])
    result = np.sort(selected)
    check(len(np.unique(result)) == n and np.array_equal(quota, np.bincount(y[result])), "quota")
    return result


@lru_cache(maxsize=1)
def training():
    return f.get("train")


class Supplement(Bank):
    def rows(self, y):
        data = training()
        np.testing.assert_array_equal(y, data["label"])
        if self.family == "fine":
            return np.arange(len(y))
        return allocate(y, data["az"], self.n, self.seed)

    def rules(self):
        if self.family == "uniform":
            return [Rule("nearest", 32), Rule("adaptive", s.MAIN)]
        rules = []
        for gap in OPT["fine_exclusions"]:
            rules.extend((Rule("nearest", 32, gap=gap), Rule("adaptive", s.MAIN, gap=gap)))
            rules.extend(Rule("random_drop", 32, gap=gap, rep=seed) for seed in G["placebo_seeds"])
        return rules


def banks():
    yield Supplement("fine", 2334)
    for n in G["sizes"]:
        for seed in G["seeds"]:
            yield Supplement("uniform", n, seed)


def signature():
    check(digest(s.FROZEN) == OPT["primary_freeze"], "base changed")
    return dict(primary=OPT["primary_freeze"], code=digest(Path(__file__)), spec=digest(FILE))


def lock():
    meta = read(FROZEN)
    check(meta["inputs"] == signature() and meta["calibration"] == digest(CAL), "supplement lock")
    return meta


def calibrate():
    f.archive()
    f.lock()
    if FROZEN.exists():
        lock()
        print("Supplement already frozen")
        return
    sig = signature()
    start = stamp()
    space = s.Space(["cal"])
    rows, config, cuts = {}, {}, {}
    for bank in banks():
        values, summary = s.run_bank(space, bank)
        config[bank.key] = dict(**asdict(bank), **summary)
        for name, value in values.items():
            uid = bank.key + "__" + name
            rows[uid] = value[:, 0]
            cuts[uid] = [s.l.cutoff(rows[uid], rate) for rate in s.E["nominal_fpr"]]
    check(len(cuts) == sum(len(b.rules()) for b in banks()), "duplicate")
    f.pack(CAL, rows, sig)
    write(
        FROZEN, dict(inputs=sig, start=start, at=stamp(), calibration=digest(CAL), config=config, limits=cuts)
    )
    lock()
    print("Supplement frozen", len(config), "banks", len(cuts), "rules", digest(FROZEN), flush=True)


def score_path(bank):
    return BASE / "scores" / (bank.key + ".npz")


def metadata(bank):
    return dict(bank=asdict(bank), inputs=digest(OUT / "evaluation.json"), freeze=digest(FROZEN), tags=s.TAGS)


def read_scores(bank):
    data = f.unpack(score_path(bank), metadata(bank))
    check(list(data) == [r.key for r in bank.rules()], "settings")
    return data


def evaluate():
    f.archive()
    f.verified_evaluation()
    cfg = lock()
    space = s.Space(s.TAGS)
    files = {}
    for i, bank in enumerate(banks()):
        path = score_path(bank)
        if path.with_suffix(".json").exists():
            read_scores(bank)
        else:
            values, summary = s.run_bank(space, bank)
            check(dict(**asdict(bank), **summary) == cfg["config"][bank.key], "selection")
            f.pack(path, values, dict(**metadata(bank), sizes=space.sizes))
        files[bank.key] = digest(path)
        if i % 20 == 0:
            print(i, bank.key, flush=True)
    write(
        STAMP,
        dict(
            inputs=digest(OUT / "evaluation.json"),
            freeze=digest(FROZEN),
            outputs=files,
            at=stamp(),
            tags=s.TAGS,
            sizes=space.sizes,
        ),
    )
    print("Supplement done", len(files), "banks", sum(space.sizes), "rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("calibrate", "evaluate"))
    options = parser.parse_args()
    with threadpool_limits(1, user_api="blas"):
        if options.step == "calibrate":
            calibrate()
        else:
            evaluate()
