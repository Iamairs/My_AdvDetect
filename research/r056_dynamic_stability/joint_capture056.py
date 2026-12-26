"""Separate tracks for the post-hoc loss comparison, on precisely the original images."""

import time

import numpy as np

from base056 import R, check, reader, classifier, config, digest, signed, hash_array, read
from capture056 import E, I, path, get, inputs, extract, binding
from finetune056 import OPT, TARGET, RECORD, load_finetuned

RULE = config("joint_checks056.yaml")


def joint_binding(tag):
    parent = read(path("signed", tag).with_suffix(".json"))
    return dict(
        binding("joint", tag),
        repair=digest(TARGET),
        repair_record=digest(RECORD),
        loss_and_extraction=signed(
            "finetune056.py", "joint_capture056.py", "followup.yaml", "joint_checks056.yaml"
        ),
        pixels=parent["pixels"],
        from_signed=parent["sha256"],
        disruption="signed",
    )


def read_joint(tag):
    return reader().read_pack(path("joint", tag), joint_binding(tag))


def match_first_counts(out, reference, batch, fn):
    """Revisit only the original batches with a one-pixel discrepancy at a CE tie.

    Keep the first repeat matching the archived mask count. Neither labels nor detection
    scores enter this check. Requiring the same count does not certify identical locations.
    """
    original = out["holes"][:, 0].copy()
    difference = np.abs(original - reference)
    check(np.all(difference <= RULE["max_count_difference"]), "unexpected initial mask")
    log = []
    for start in np.unique(np.flatnonzero(difference) // batch) * batch:
        sl = slice(start, start + batch)
        counts = original[sl].tolist()
        for i in range(RULE["max_repeats"]):
            candidate = fn(sl)
            if np.array_equal(candidate["holes"][:, 0], reference[sl]):
                for key in out:
                    out[key][sl] = candidate[key]
                log.append(
                    dict(start=int(start), before=counts, after=reference[sl].tolist(), tries=i + 1)
                )
                break
        else:
            raise ValueError(("could not reproduce original tie count", int(start)))
    return log


def run():
    R["sleep_factor"] = OPT["sleep_factor"]
    check(set(OPT["tags"]) == set(E["disruption"]["tags"]), "changed comparison inputs")
    d = reader()
    net = classifier(d)
    repair = load_finetuned()
    original = d.clean("normal")
    pace = d.Pace()
    for tag in OPT["tags"]:
        dest = path("joint", tag)
        if dest.exists() and dest.with_suffix(".json").exists():
            read_joint(tag)
            print("verified", tag, flush=True)
            continue
        baseline = get("signed", tag)
        identity = joint_binding(tag)
        start = time.monotonic()
        rest = pace.rest
        x, meta, extra = inputs(d, original, tag)
        check(hash_array(x) == identity["pixels"], ("image mismatch", tag))
        for k in ("ids", "scene", "fold", "label", "archived_pred"):
            check(np.array_equal(baseline[k], meta[k]), ("different samples", tag, k))
        out = extract(net, repair, "signed", x, meta["ids"], pace)
        retries = match_first_counts(
            out,
            baseline["holes"][:, 0],
            R["batch"],
            lambda sl: extract(net, repair, "signed", x[sl], meta["ids"][sl], pace),
        )
        check(set(out) == {"initial", "logits", "features", "coverage", "holes"}, "missing tracks")
        check(out["features"].shape == (len(x), I["loops"], 2, 2, 3), "feature shape")
        check(all(np.isfinite(v).all() for v in out.values()), "nonfinite joint trajectory")
        check(np.all(np.diff(out["coverage"], axis=1) >= 0), "coverage")
        check(np.array_equal(out["initial"].argmax(1), baseline["pred"]), ("predictions", tag))
        check(np.array_equal(out["holes"][:, 0], baseline["holes"][:, 0]), ("first mask", tag))
        check(np.array_equal(out["initial"], baseline["initial"]), ("classifier output", tag))
        info = dict(
            **identity,
            **extra,
            first_count_replays=retries,
            n=len(x),
            success=int(baseline["success"].sum()),
            peak_C=pace.maximum,
            rest=pace.rest - rest,
            seconds=time.monotonic() - start,
            min_holes=float(out["holes"].min()),
            max_holes=float(out["holes"].max()),
        )
        d.store_pack(dest, {**baseline, **out}, info)
        print(
            "joint",
            tag,
            len(x),
            "success",
            info["success"],
            "time %.1f" % info["seconds"],
            "peak",
            pace.maximum,
            flush=True,
        )
        del x, out, baseline


if __name__ == "__main__":
    run()
