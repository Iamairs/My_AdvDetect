"""Check whether the two-observation permutation result persists with different conditions.

No new model is proposed. The DSS masks computed for that same input supply the cardinalities.
The constant-overlap control uses only the three median counts on the normal training fold.
"""

import argparse
import time
import numpy as np
import pandas as pd
import torch

from advdetect.detectors.baselines.dss import observe
from base056 import (
    DEV,
    P,
    R,
    TAGS,
    reader,
    classifier,
    check,
    config,
    signed,
    read,
    hash_array,
    paced,
)
from capture056 import ORDER, inputs, path, binding, get, E
from diagnose056 import noise_thresholds
from intervals056 import evaluate, prepare, report
from overlap056 import CFG, STEPS, FIVE, masks, orders, read_control
from readout056 import PROJECT, SOURCE, dataset, representation, project_result, save
from train056 import load_repair

AUX = config("overlap_checks056.yaml")
KEY = AUX["norm"]


def reference_counts():
    check(AUX["constant_rule"] == "median_of_normal_fit", "unsupported counts")
    n = get("signed", "normal")
    fit = n["fold"] == PROJECT["train"]
    return {
        k: np.rint(np.median(n[k][fit, :STEPS], axis=0)).astype(int).tolist()
        for k in ("holes", "coverage")
    }


def identity(mode, tag, constant):
    src = read(path("signed", tag).with_suffix(".json"))
    return dict(
        binding(mode, tag),
        inputs_sha=src["sha256"],
        pixels=src["pixels"],
        recipe=signed(
            "overlap056.py", "overlap056.yaml", "overlap_checks056.py", "overlap_checks056.yaml"
        ),
        steps=STEPS,
        counts=constant if mode == "constant" else "per_image",
        seed=AUX["replication_seed"] if mode == "replicated" else CFG["seed"],
    )


def collect():
    check(AUX["reference"] == "permuted", "reference masks")
    check(set(ORDER) == set(CFG["groups"] + AUX["extra"]), "unexpected input labels")
    d = reader()
    net, repair = classifier(d), load_repair()
    normal = d.clean("normal")
    size = max(len(normal), len(d.external_records()))
    pixels = int(np.prod(normal.shape[1:]))
    primary = orders(size, pixels)
    rng = np.random.default_rng(AUX["replication_seed"])
    secondary = np.stack([rng.permutation(pixels).astype(np.uint16) for _ in range(size)])
    pace = d.Pace()
    R["sleep_factor"] = CFG["runtime_sleep_factor"]
    constant = reference_counts()
    print("normal fit median", constant, flush=True)
    for tag in [*AUX["extra"], *CFG["groups"]]:
        modes = ["perm_extra"] if tag in AUX["extra"] else AUX["replication"]
        src = get("signed", tag)
        x = None
        for mode in modes:
            dest = path(mode, tag)
            meta = identity(mode, tag, constant)
            if dest.is_file() and dest.with_suffix(".json").exists():
                d.read_pack(dest, meta)
                print("verified", mode, tag, flush=True)
                continue
            if x is None:
                x, desc, _ = inputs(d, normal, tag)
                check(hash_array(x) == meta["pixels"], "changed images")
                np.testing.assert_array_equal(src["ids"], desc["ids"])
            order = secondary if mode == "replicated" else primary
            hole, cover = [
                np.tile(constant[k], (len(x), 1)) if mode == "constant" else src[k][:, :STEPS]
                for k in ["holes", "coverage"]
            ]
            batches = {}
            begin = time.monotonic()
            for j in range(0, len(x), R["batch"]):
                sl = slice(j, j + R["batch"])
                b = masks(order[src["ids"][sl]], x.shape[1:], hole[sl], cover[sl])
                with paced(pace):
                    y = torch.from_numpy(np.array(x[sl], copy=True)).to(DEV)
                    m = torch.from_numpy(b).to(DEV)
                    z = observe(
                        net,
                        repair,
                        y,
                        loops=STEPS,
                        rate=P["mask_fraction"],
                        mask_rule="random",
                        random_mask=lambda step, _: m[step],
                    )
                    for k, v in z.items():
                        batches.setdefault(k, []).append(v.cpu().numpy())
            result = {k: np.concatenate(v) for k, v in batches.items()}
            for k, ref in (("initial", src["initial"]), ("holes", hole), ("coverage", cover)):
                np.testing.assert_array_equal(result[k], ref)
            check(np.isfinite(result["features"]).all(), "finite features")
            meta.update(
                n=len(x),
                success=int(src["success"].sum()),
                max_holes=float(hole.max()),
                seconds=time.monotonic() - begin,
                peak_C=pace.maximum,
            )
            d.store_pack(dest, {**src, **result}, meta)
            print(mode, tag, "%.1f s" % meta["seconds"], "max temp", pace.maximum, flush=True)
        del x


def analyze(extra_only):
    d = reader()
    constant = reference_counts()
    data = {t: read_control(t) for t in CFG["groups"]}
    for t in AUX["extra"]:
        mode = "perm_extra"
        data[t] = d.read_pack(path(mode, t), identity(mode, t, constant))
    check(set(data) == set(ORDER), "incomplete controls")
    ref = dataset("signed", TAGS, ["external", *E["noise"]["additional"]])
    for t, a in data.items():
        for k in ("ids", "pred", "initial", "scene", "fold", "success"):
            np.testing.assert_array_equal(a[k], ref[t][k])
        for k in ("holes", "coverage"):
            np.testing.assert_array_equal(a[k], ref[t][k][:, :STEPS])
    v = representation(data, norm=KEY, steps=STEPS)
    results = []
    for src in (SOURCE, "pooled"):
        results.extend(project_result(data, v, TAGS, src, "full")[0])
    summary = pd.DataFrame(results)
    save("checks/permuted_project", summary)
    noise_thresholds(data, TAGS, "checks/permuted_")
    print(
        summary[(summary.source == "pooled") & (summary.alpha == PROJECT["fpr"][0])][
            [
                "tag",
                "n",
                "tp",
                "tpr",
                "auc",
                "common_tpr_at_fpr",
                "normal",
                "external",
                "speckle",
                "gaussian4",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if extra_only:
        return
    base = {k: data[k] for k in CFG["groups"]}
    groups = {"full": base}
    for mode in AUX["replication"]:
        group = {t: d.read_pack(path(mode, t), identity(mode, t, constant)) for t in CFG["groups"]}
        for t, a in group.items():
            for k in ("ids", "pred", "initial", "scene", "fold", "success"):
                np.testing.assert_array_equal(a[k], base[t][k])
            if mode == "constant":
                # The first observation shares the same retained count except rare threshold ties.
                j = a["holes"][:, 0] == base[t]["holes"][:, 0]
                np.testing.assert_array_equal(a["features"][j, 0], base[t]["features"][j, 0])
        groups[mode] = group
        noise_thresholds(group, FIVE, "checks/" + mode + "_")
    pack = prepare(base)
    rows = []
    for training in ["pooled", SOURCE]:
        outcomes = {key: evaluate(z, pack, training, "steps_2", KEY) for key, z in groups.items()}
        rows.extend(report(outcomes, training, KEY))
    table = pd.DataFrame(rows)
    save("checks/overlap_repeat", table)
    print(
        table[(table.training == "pooled") & table.metric.isin(["tpr", "same_fpr", "noise_8"])]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="+", choices=["capture", "extra", "report"])
    for stage in parser.parse_args().stage:
        if stage == "capture":
            collect()
        else:
            analyze(stage == "extra")
