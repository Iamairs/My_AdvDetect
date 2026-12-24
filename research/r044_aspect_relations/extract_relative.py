"""Collect the missing first differences of the four off-center locations."""

import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from threadpoolctl import threadpool_limits

# Import r044 before the older r040 namesake enters sys.path.
from extract import images, external_images, load_net, translate, read_images, capture
from settings import (
    CENTERS,
    CONFIG,
    DEST,
    HERE,
    MODELS,
    OFFSETS,
    OPT,
    PLAN,
    PRIOR,
    SITES,
    TAGS,
    bound_pack,
    json_write,
    read_json,
    require,
    role_file,
    sha,
)
from common import verified
from stress_inputs import T, transform

RULE = HERE / "relative_peak.yaml"
SPEC = yaml.safe_load(RULE.read_text("utf-8"))
NORMAL = yaml.safe_load((HERE / "normal_checks.yaml").read_text("utf-8"))["conditions"]
SCHEDULE = ["normal", "external", *TAGS, *["shift_" + k for k in ["normal", *TAGS]]]
if SPEC["normal_transforms"]:
    SCHEDULE.extend(NORMAL)


def scan(net, taps, x, device):
    h, w = x.shape[-2:]
    # All positions of a given query use exactly the same reflected image.
    y = F.pad(x, (2, 2, 2, 2), mode="reflect")
    points = []
    for dy, dx in SITES:
        a = y[:, :, 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w].contiguous()
        logits, vectors = capture(net, taps, a.split(OPT["batch"]), device)
        if (dy, dx) == (0, 0):
            pred = logits.argmax(1)
        points.append(vectors[0].numpy().astype(float))
    x = np.stack(points, 1)
    step = x[:, : len(CENTERS), None] - x[:, OFFSETS]
    first = np.mean(step * step, axis=(2, 3))
    # Equivalent to center minus the mean of four neighbors, with a different summation order.
    second = np.mean(np.square(step.mean(2)), axis=2)
    # Exact variance decomposition provides an independent arithmetic check.
    variance = np.var(x[:, OFFSETS], axis=2).mean(2)
    np.testing.assert_allclose(first, second + variance, rtol=1e-10, atol=1e-13)
    return dict(first=first, second=second, center=x[:, 0], pred=pred)


def identity():
    return {
        p.name: sha(p)
        for p in [
            CONFIG,
            RULE,
            HERE / "extract.py",
            HERE / "extract_relative.py",
            HERE / "settings.py",
            HERE / "normal_checks.yaml",
            PRIOR / "stress_inputs.py",
            PRIOR / "prepare.py",
            PRIOR / "response.yaml",
            PRIOR / "orbit.py",
            PRIOR / "orbit.yaml",
        ]
    }


def run(name, normal, extra, device):
    _, _, ev, _, _ = verified(name)
    net, taps, cfg, binding = load_net(name, device)
    folder = DEST / name / "relative_peak"
    folder.mkdir(exist_ok=True)
    code = identity()
    for tag in SCHEDULE:
        out = folder / (tag + ".npz")
        header = out.with_suffix(".json")
        reference = DEST / name / "normal" / out.name if tag in NORMAL else role_file(name, tag)
        bound = dict(
            code=code,
            source=sha(reference),
            role=tag,
            model=name,
            checkpoint=PLAN["models"][name]["checkpoint"],
            tap=binding["taps"][-1],
        )
        if header.exists() and out.exists():
            meta = read_json(header)
            if all(meta.get(k) == v for k, v in bound.items()) and meta["sha256"] == sha(out):
                print("verified", name, tag, flush=True)
                continue
        start = time.monotonic()
        cached = bound_pack(reference)
        if tag in NORMAL:
            a = transform(normal, tag, T["rng"] + T["conditions"].index(tag))
        else:
            a = images(tag.removeprefix("shift_"), name, normal, extra, ev, cfg, binding)
        require(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, tag)
        result = []
        for block in torch.from_numpy(a).split(OPT["chunk"]):
            if tag.startswith("shift_"):
                block = translate(block, *OPT["shift"])
            result.append(scan(net, taps[-1:], block, device))
        z = {k: np.concatenate([b[k] for b in result]) for k in result[0]}
        require(np.array_equal(cached["logits"].argmax(1), z["pred"]), (tag, "prediction"))
        old = cached["curvature_late"] if tag in NORMAL else cached["energy_late"]
        new = z["second"][:, 0] if tag in NORMAL else z["second"]
        audit = {}
        for key, left, right in [
            ("center", cached["late"], z["center"]),
            ("first", cached["first_late"], z["first"][:, 0]),
            ("second", old, new),
        ]:
            np.testing.assert_allclose(
                left, right, rtol=SPEC["check_rtol"], atol=SPEC["check_atol"]
            )
            audit[key] = float(np.max(abs(left - right)))
        require(z["first"].shape == (len(a), len(CENTERS)) and np.all(z["first"] >= 0), tag)
        np.savez(out, first=z["first"], second=z["second"])
        seconds = time.monotonic() - start
        json_write(
            header, dict(**bound, n=len(a), sha256=sha(out), max_error=audit, seconds=seconds)
        )
        print(name, tag, len(a), round(seconds, 1), audit, flush=True)
        del z, cached, a, result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    chosen = parser.parse_args().models or SPEC["model_order"]
    require(set(chosen) <= set(MODELS) and len(SITES) == SPEC["sites"], "capture plan")
    torch.set_num_threads(2)
    with torch.inference_mode(), threadpool_limits(1, user_api="blas"):
        clean = read_images()[-1]
        unseen = external_images()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for model in chosen:
            run(model, clean, unseen, device)
