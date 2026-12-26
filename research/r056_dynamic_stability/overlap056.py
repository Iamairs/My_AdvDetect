"""Which aspect of the first two DSS masks matters?

Randomize spatial locations while retaining each image's exact hole counts and intersection.
The overlap is obtained from its own original DSS run. This is an explanatory control only.
"""

import argparse
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from advdetect.detectors.baselines.dss import observe
from base056 import (
    DEV,
    R,
    P,
    TAGS,
    reader,
    classifier,
    check,
    hash_array,
    config,
    paced,
    read,
    signed,
)
from capture056 import get, inputs, path, binding, E
from intervals056 import prepare, evaluate, report
from readout056 import PROJECT, PAPER, NORMS, SOURCE, dataset, save, threshold
from train056 import load_repair

CFG = config("overlap056.yaml")
STEPS = CFG["iterations"]
FIVE = PAPER["matched"]


def new_locations(data):
    n = data["normal"]
    alpha = PROJECT["fpr"][0]
    z = {t: a["coverage"][:, 1] - a["holes"][:, 0] for t, a in data.items()}
    cut = threshold(z["normal"][n["fold"] == PROJECT["calibrate"]], alpha)
    rows = []
    for tag, a in data.items():
        test = a["fold"] == PROJECT["test"]
        if tag in TAGS:
            test &= a["success"]
        counts = z[tag][test]
        changed = a["logits"][test, 0, 0].argmax(-1) != a["pred"][test]
        flagged = counts > cut
        rows.append(
            dict(
                tag=tag,
                n=len(counts),
                cut=cut,
                median=np.median(counts),
                median_changed=np.median(counts[changed]) if changed.any() else np.nan,
                median_unchanged=np.median(counts[~changed]) if (~changed).any() else np.nan,
                changed=changed.sum(),
                flagged=flagged.sum(),
                both=(flagged & changed).sum(),
                flag_only=(flagged & ~changed).sum(),
                change_only=(changed & ~flagged).sum(),
            )
        )
    save("checks/new_locations", pd.DataFrame(rows))


@lru_cache(maxsize=1)
def orders(size, pixel_count):
    # No image, label, or attack enters the permutation. The same ID always has the same ordering.
    check(pixel_count <= 65536, "index width")
    rng = np.random.default_rng(CFG["seed"])
    return np.stack([rng.permutation(pixel_count).astype(np.uint16) for _ in range(size)])


def masks(order, shape, h, c):
    check(h.shape == c.shape == (len(order), 2), "requires two observations")
    out = np.ones((2, len(order), order.shape[-1]), np.float32)
    for j, seq in enumerate(order):
        first, second = h[j].astype(int)
        additional = int(c[j, 1]) - first
        common = second - additional
        check(
            0 <= common <= first and 0 <= additional <= second and c[j, 0] == first, "bad overlap"
        )
        out[0, j, seq[:first]] = 0
        out[1, j, seq[:common]] = 0
        out[1, j, seq[first : first + additional]] = 0
    return out.reshape(2, len(order), *shape)


def metadata(tag):
    record = read(path("signed", tag).with_suffix(".json"))
    return dict(
        binding("permuted", tag),
        control_source=signed("overlap056.py", "overlap056.yaml"),
        source_pack=record["sha256"],
        pixels=record["pixels"],
        steps=STEPS,
    )


def read_control(tag):
    return reader().read_pack(path("permuted", tag), metadata(tag))


def capture():
    d = reader()
    R["sleep_factor"] = CFG["runtime_sleep_factor"]
    check(STEPS == 2 and set(CFG["groups"]) == set(E["disruption"]["tags"]), "control")
    net, repair = classifier(d), load_repair()
    normal = d.clean("normal")
    size = max(len(normal), len(d.external_records()))
    pace = d.Pace()
    for tag in CFG["groups"]:
        f = path("permuted", tag)
        if f.exists() and f.with_suffix(".json").exists():
            read_control(tag)
            print("verified permuted", tag, flush=True)
            continue
        start = time.monotonic()
        x, meta, _ = inputs(d, normal, tag)
        base = get("signed", tag)
        info = metadata(tag)
        check(hash_array(x) == info["pixels"], "different inputs")
        check(np.array_equal(meta["ids"], base["ids"]), "different IDs")
        order = orders(size, int(np.prod(x.shape[1:])))
        outputs = {}
        for j in range(0, len(x), R["batch"]):
            b = slice(j, j + R["batch"])
            locations = masks(
                order[base["ids"][b]], x.shape[1:], base["holes"][b, :2], base["coverage"][b, :2]
            )
            with paced(pace):
                m = torch.from_numpy(locations).to(DEV)
                y = torch.from_numpy(np.array(x[b], copy=True)).to(DEV)
                r = observe(
                    net,
                    repair,
                    y,
                    loops=STEPS,
                    rate=P["mask_fraction"],
                    mask_rule="random",
                    random_mask=lambda step, _: m[step],
                )
                for key, v in r.items():
                    outputs.setdefault(key, []).append(v.cpu().numpy())
        out = {k: np.concatenate(v) for k, v in outputs.items()}
        for k in ("holes", "coverage"):
            np.testing.assert_array_equal(out[k], base[k][:, :STEPS])
        np.testing.assert_array_equal(out["initial"], base["initial"])
        check(np.isfinite(out["features"]).all(), tag)
        info.update(
            n=len(x),
            success=int(base["success"].sum()),
            max_holes=float(out["holes"].max()),
            peak_C=pace.maximum,
            seconds=time.monotonic() - start,
        )
        d.store_pack(f, {**base, **out}, info)
        print(tag, len(x), "%.1f s" % info["seconds"], pace.maximum, flush=True)
        del x, base, out


def compare():
    modes = CFG["diagnostics"]
    data = {mode: dataset(mode, FIVE, ["external"]) for mode in modes if mode != "permuted"}
    data["permuted"] = {t: read_control(t) for t in CFG["groups"]}
    ref = data["signed"]
    for mode, group in data.items():
        for tag, a in group.items():
            for k in ("ids", "scene", "label", "pred", "fold", "success"):
                np.testing.assert_array_equal(a[k], ref[tag][k])
            if mode == "permuted":
                for k in ("holes", "coverage"):
                    np.testing.assert_array_equal(a[k], ref[tag][k][:, :STEPS])
    result = []
    pack = prepare(ref)
    for norm in NORMS["compare"]:
        for training in ("pooled", SOURCE, "matched"):
            stats = {}
            for mode in modes:
                stats["full" if mode == "signed" else mode] = evaluate(
                    data[mode], pack, training, "steps_" + str(STEPS), norm
                )
            result.extend(report(stats, training, norm))
    df = pd.DataFrame(result)
    save("checks/overlap", df)
    print(
        df[
            (df.norm == NORMS["combined"])
            & (df.training == "pooled")
            & df.metric.isin(["tpr", "same_fpr"])
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["counts", "capture", "report"], nargs="+")
    for task in parser.parse_args().stage:
        if task == "counts":
            new_locations(dataset("signed", TAGS, ["external", *E["noise"]["additional"]]))
        elif task == "capture":
            capture()
        else:
            compare()
