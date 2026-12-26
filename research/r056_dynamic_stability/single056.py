"""Reproduce an original-sized inference batch using copies of the same single image."""

import numpy as np
import pandas as pd
import torch

from base056 import (
    DEV,
    HERE,
    OUT,
    P,
    R,
    check,
    config,
    digest,
    hash_array,
    paced,
    read,
    reader,
    write,
)
from capture056 import ORDER, get, inputs, path
from infer056 import load, reference_input
from readout056 import save, REPORT
from replay056 import ALPHA, NORM, saved_scores


def replay():
    d = reader()
    pace = d.Pace()
    normal = d.clean("normal")
    monitor, cut = load("pooled", ALPHA, DEV, NORM)
    detector = read(OUT / "detectors" / NORM / "pooled.json")
    file = REPORT / "audit/single_image.csv"
    run = pd.read_csv(file, encoding="utf-8")
    rows = []
    check(
        len(run) == len(ORDER) * config("followup.yaml")["analysis"]["audit_samples_per_tag"],
        "incomplete",
    )
    for tag in ORDER:
        a = get("signed", tag)
        x, meta, _ = inputs(d, normal, tag)
        check(hash_array(x) == read(path("signed", tag).with_suffix(".json"))["pixels"], tag)
        lookup = {v: i for i, v in enumerate(meta["ids"])}
        expected = saved_scores(a, detector)
        for row in run[run.tag == tag].itertuples():
            i = lookup[row.id]
            np.testing.assert_allclose(row.old_score, expected[i], rtol=1e-9, atol=1e-9)
            tail = (i // R["batch"] + 1) * R["batch"] > len(x)
            with paced(pace):
                image = torch.from_numpy(np.array(x[i : i + 1], copy=True)).to(DEV)
                batch = reference_input(image, "reference")
                z = monitor.decision(batch)
                score = z[0].item()
                within = float((z - z[0]).abs().max())
                check(np.isfinite(score) and np.isfinite(within), "nonfinite")
            rows.append(
                dict(
                    tag=tag,
                    id=row.id,
                    partial_original_batch=tail,
                    original=expected[i],
                    native=row.single_score,
                    reference=score,
                    native_flip=(row.single_alarm != row.old_alarm),
                    reference_flip=bool((score > cut) != row.old_alarm),
                    absolute_error=abs(score - expected[i]),
                    within_batch_max=within,
                )
            )
        print(
            tag,
            sum(q["reference_flip"] for q in rows if q["tag"] == tag),
            "alarms differ",
            "largest change",
            max(q["absolute_error"] for q in rows if q["tag"] == tag),
            flush=True,
        )
        del x
    df = pd.DataFrame(rows)
    save("audit/single_reference", df)
    record = dict(
        n=len(df),
        part_batch=int(df.partial_original_batch.sum()),
        native_flip=int(df.native_flip.sum()),
        reference_flip=int(df.reference_flip.sum()),
        original_full_batch_flip=int(df.reference_flip[~df.partial_original_batch].sum()),
        max_difference=float(df.absolute_error.max()),
        max_full_batch_difference=float(df.absolute_error[~df.partial_original_batch].max()),
        median_difference=float(df.absolute_error.median()),
        within_batch_max=float(df.within_batch_max.max()),
        peak_C=pace.maximum,
        model=P["weight"],
        source=digest(HERE / "single056.py"),
        monitor=digest(HERE / "infer056.py"),
        original_samples=digest(file),
    )
    write(REPORT / "audit/single_reference.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    replay()
