"""Each query changes only the order of a single pair. No gradients or generated attacks."""
import argparse
import hashlib
import sys
import time

import numpy as np
import torch
from common051 import (P, Q, OUT, ROOT, data, MODEL, TAGS, DEV, classifier, load_result,
                       hashes, require, panel, select_images, setup)

SOURCE = hashes("capture051.py")


def pairs(seed, count, side, border):
    rng = np.random.default_rng(seed)
    grid = np.arange(side * side).reshape(side, side)[border:side-border, border:side-border]
    edges = np.concatenate([np.stack([g[:, :-1].ravel(), g[:, 1:].ravel()], axis=1)
                            for g in (grid, grid.T)])
    used = np.zeros(side * side, dtype=bool)
    keep = []
    for a, b in rng.permutation(edges):
        if not (used[a] or used[b]):
            keep.append((a, b))
            used[[a, b]] = True
            if len(keep) == count:
                return np.array(keep)
    raise ValueError("Not enough disjoint pairs")


def coordinates(n):
    return pairs(Q["seed"], n, Q["side"], Q["border"])


def swaps(image, coords):
    flat = image.reshape(-1)
    l, r = coords.unbind(1)
    a = flat.expand(len(l), -1).clone()
    i = torch.arange(len(l), device=image.device)
    a[i, l] = flat[r]
    a[i, r] = flat[l]
    return a.reshape(-1, *image.shape)


@torch.inference_mode()
def response(net, x, coords, pace, batch):
    """Always compare scores from the same FP32 kernels, including the unmodified row."""
    require(len(coords) % batch == 0, "batch")
    images = torch.as_tensor(x, device=DEV)
    queries = torch.as_tensor(coords, device=DEV)
    scores = []
    for part in images.split(batch):
        pace()
        scores.append(net(part[torch.arange(batch, device=DEV) % len(part)])[:len(part)])
    clean = torch.cat(scores)
    chunks = []
    tick = time.perf_counter()
    for i, img in enumerate(images):
        parts = []
        for sub in queries.split(batch):
            pace()
            parts.append(net(swaps(img, sub)))
        chunks.append(torch.cat(parts))
        if i == 0 or (i+1) % 16 == 0 or i+1 == len(x):
            torch.cuda.synchronize()
            sec = time.perf_counter()-tick
            print(f"{i+1}/{len(x)}  {sec:.1f}s  {(i+1)*len(coords)/sec:.0f} swaps/s  "
                  f"{pace.maximum}C peak, {pace.rest:.1f}s cooling", flush=True)
    raw = torch.stack(chunks)
    return clean.cpu().numpy(), (clean[:, None, :] - raw).cpu().numpy()


def path(tag, count):
    return OUT / ("responses_"+str(count)) / (tag+".npz")


def meta(tag, count):
    return dict(tag=tag, source=SOURCE, count=count, weight=P["weight"])


def load(tag, count):
    return data.read_pack(path(tag, count), meta(tag, count))


def capture(net, tag, normal, pace, coords):
    count = len(coords)
    dest = path(tag, count)
    x, ix = select_images(tag, normal)
    fingerprint = hashlib.sha256(x).hexdigest()
    if dest.exists() and dest.with_suffix(".json").exists():
        pack = data.read_pack(dest, dict(meta(tag, count), images=fingerprint))
        require(np.array_equal(pack["index"], ix) and np.array_equal(pack["coords"], coords), tag)
        print("verified", tag, flush=True)
        return
    t0 = time.perf_counter()
    print("start", tag, len(x), count, flush=True)
    z, d = response(net, x, coords, pace, Q["batch"])
    require(np.isfinite(z).all() and np.isfinite(d).all(), tag)
    u = x.reshape(len(x), -1)
    tie = u[:, coords[:, 0]] == u[:, coords[:, 1]]
    equal_max = float(np.abs(d[tie]).max(initial=0))
    require(equal_max < Q["min_logit_diff"]/2, ("numerical drift", equal_max))
    old = load_result("normal" if tag == "calibration" else tag)
    changed = int((old["pred"][ix] != z.argmax(1)).sum())
    seconds = time.perf_counter() - t0
    data.store_pack(dest, dict(z=z, delta=d, index=ix, coords=coords),
                    dict(meta(tag, count), images=fingerprint, n=len(x), seconds=seconds,
                         tied_pairs=int(tie.sum()), max_tie_error=equal_max,
                         changed=changed, peak_C=pace.maximum, cooling=pace.rest,
                         peak_MiB=torch.cuda.max_memory_allocated()/2**20))
    print(f"{tag} {seconds:.1f}s, same-value error {equal_max:.3g}, historical changes {changed}",
          flush=True)


def run(tags):
    setup()
    normal = data.clean("normal")
    net, pace = classifier(), data.Pace()
    screen, cal = panel()
    coords = coordinates(max(Q["counts"]))
    from common import SUP
    cfg, b = data.inventory(MODEL)
    data.write(OUT/"inputs.json", dict(
        source=SOURCE, dataset=data.manifest()["dataset_version"], manifest=data.P["manifest"],
        checkpoint=str((ROOT / cfg["checkpoint"]).relative_to(ROOT)), weight=b["checkpoint_sha256"],
        caches=b["cache_sha256"], supplement=data.digest(SUP), context=data.P["context"][MODEL],
        external=data.P["external_hash"], data_split=data.P["source"], fold_seed=data.P["fold_seed"],
        screen=screen.tolist(), calibration=cal.tolist(), source_reader=data.signatures(),
        torch=str(torch.__version__), numpy=np.__version__, python=sys.version, device=torch.cuda.get_device_name(),
        tf32=torch.backends.cudnn.allow_tf32, deterministic=torch.backends.cudnn.deterministic))
    for tag in tags:
        capture(net, tag, normal, pace, coords)


if __name__ == "__main__":
    options = Q["priority"] + Q["controls"] + ["q8_"+k for k in TAGS]
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    require(all(t in options for t in args.tags), "unknown inputs")
    run(args.tags or Q["priority"])
