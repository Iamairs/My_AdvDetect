"""Extract per-chip scores without mixing clean/attack storage or calibration roles."""

import argparse
import time
import numpy as np
import torch

from study import (P, DEV, OUT, MODELS, TAGS, Pace, cached, classifier, clean, digest, external,
                   external_records, inventory, labels, read, read_pack, records, require,
                   signatures, store_pack, subset)
from denoise import load_denoiser, model_path
from scoring import batch_scores, S

Q8 = "q8_"


def source():
    return signatures("directions.py", "scoring.py", "denoise.py", "capture.py")


def noise_block(ids, shape, repeats, seed):
    # Common random numbers for all conditions on the same base chip, irrespective of
    # batching or a missing subset of IDs. No generated noise depends on pixel values.
    rng = torch.Generator(device="cpu")
    rows = [torch.randn((repeats, *shape), generator=rng.manual_seed(seed * 65537 + int(i)))
            for i in ids]
    return torch.stack(rows, dim=1).to(DEV)


def extract(net, model, a, ids, repeats, seed, pace, other=None):
    require(len(a) == len(ids) and a.dtype == np.float32, "input format")
    require(a.min() >= 0 and a.max() <= 1 and np.isfinite(a).all(), "range")
    rng = torch.Generator(device=DEV).manual_seed(seed + 12013)
    parts = []
    for i in range(0, len(a), P["batch"]):
        pace()
        sl = slice(i, i + P["batch"])
        x = torch.from_numpy(a[sl]).to(DEV)
        noise = noise_block(ids[sl], a.shape[1:], repeats, seed)
        rows = batch_scores(net, model, x, noise, rng, other)
        parts.append({k: v.cpu().numpy() for k, v in rows.items()})
    pack = {k: np.concatenate([c[k] for c in parts]) for k in parts[0]}
    require(all(np.isfinite(arr).all() for arr in pack.values()), "non-finite scores")
    require(np.allclose(pack["correction"] - pack["injected"], pack["signed"], atol=2e-6),
            "residual decomposition")
    return pack


def save(path, scores, metadata, elapsed, pace):
    store_pack(path, scores, dict(metadata, seconds=elapsed, n=len(scores["ids"]),
                                  highest_temperature=pace.maximum, idle_seconds=pace.rest))
    print(metadata["name"], metadata["tag"], metadata["level"], len(scores["ids"]),
          round(elapsed, 1), "s", "max C", pace.maximum, "idle", round(pace.rest, 1), flush=True)


def identity(name, tag, level, repeats, seed, other=None):
    return dict(name=name, tag=tag, level=level, source=source(),
                weight=inventory(name)[1]["checkpoint_sha256"], model=digest(model_path(level)),
                repeats=repeats, seed=seed, other=other, torch=str(torch.__version__))


def current(path, meta):
    if path.exists() and path.with_suffix(".json").exists():
        prior = read(path.with_suffix(".json"))
        if all(prior.get(k) == v for k, v in meta.items()) and digest(path) == prior["sha256"]:
            print("verified", path.stem, flush=True)
            return True
    return False


def source_rows(key):
    rows = records()[key]
    return dict(ids=np.arange(len(rows)), label=labels(key), scene=np.array([r["parent_scene"] for r in rows]))


def develop(levels, pace):
    a = clean("dev")
    info = source_rows("dev")
    for name in P["primary"]:
        net = classifier(name)
        for level in levels:
            model = load_denoiser(level)
            path = OUT / "development" / name / f"sigma_{level}.npz"
            metadata = identity(name, "dev", level, S["dev_repeats"], S["dev_seed"])
            if current(path, metadata):
                continue
            start = time.monotonic()
            scores = extract(net, model, a, info["ids"], S["dev_repeats"], S["dev_seed"], pace)
            save(path, dict(scores, **info), metadata, time.monotonic() - start, pace)
        del net


def inputs(name, tag, normal):
    raw_tag = tag.removeprefix(Q8)
    if raw_tag == "cal17":
        return clean("cal17"), source_rows("cal17")
    if raw_tag in S["ordinary"]:
        from stress_inputs import transform
        x = transform(normal, raw_tag, S["ordinary_seed"] + S["ordinary"].index(raw_tag))
        return x, subset(name, "normal")
    ctx = subset(name, raw_tag)
    if raw_tag == "external":
        return external(), dict(ctx, serial=np.array([r["serial"] for r in external_records()]))
    if raw_tag == "normal":
        return normal, ctx
    x = cached(name, raw_tag, normal)
    if tag.startswith(Q8):
        x = np.rint(x * 255) / 255
    return x, ctx


def final_roles():
    return ["cal17", "normal", "external", *TAGS, *S["ordinary"], *(Q8 + t for t in TAGS)]


def seed_for(tag):
    return S["seed"] + {"external": 1, "cal17": 2}.get(tag, 0)


def evaluate(names, tags, pace):
    selection = read(OUT / "selection.json")
    require(selection["capture"] == source(), "dev scoring changed")
    level = selection["chosen"]
    model = load_denoiser(level)
    normal = clean("normal")
    require(np.array_equal(normal, np.rint(normal * 255) / 255), "normal q8")
    for name in names:
        net = classifier(name)
        alt = S["counter_backbone"][name]
        other = classifier(alt)
        for tag in tags:
            start = time.monotonic()
            path = OUT / "scores" / name / (tag + ".npz")
            counter = tag in ("normal", "external", "cal17", *S["cross_roles"])
            seed = seed_for(tag)
            meta = identity(name, tag, level, S["repeats"], seed, alt if counter else None)
            meta["selection"] = digest(OUT / "selection.json")
            if current(path, meta):
                continue
            x, ctx = inputs(name, tag, normal)
            scores = extract(net, model, x, ctx["ids"], S["repeats"], seed, pace,
                             other if counter else None)
            if tag in ("normal", "external", *TAGS):
                require(np.array_equal(scores["pred"], ctx["pred"]),
                        (name, tag, "raw replay", (scores["pred"] != ctx["pred"]).sum()))
            pack = dict(scores, **{k: v for k, v in ctx.items() if k != "pred"})
            save(path, pack, meta, time.monotonic() - start, pace)
            del x
        del net, other


def scores_for(name, tag):
    path = OUT / "scores" / name / (tag + ".npz")
    return read_pack(path, dict(source=source(), selection=digest(OUT / "selection.json"),
                                name=name, tag=tag, repeats=S["repeats"], seed=seed_for(tag)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["development", "evaluate"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tags", nargs="+", choices=final_roles(), default=final_roles())
    parser.add_argument("--levels", nargs="+", type=int, choices=P["train"]["sigmas_255"],
                        default=P["train"]["sigmas_255"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.part == "development":
        develop(args.levels, Pace())
    else:
        evaluate(args.models, args.tags, Pace())
