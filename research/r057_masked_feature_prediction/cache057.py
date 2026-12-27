"""Cache the frozen inputs and targets for training only, never the attacked examples."""
import time

import numpy as np
import torch

from base057 import (
    T, S, OUT, RUN, DEV, INFO, check, digest, hash_array, write, read, signature,
    source, checked_model, load_group, paced, validate,
)
from blocks057 import K, C, GRID, B, full_pass, views, tokens


def binding(role):
    return dict(role=role, model=INFO["weight"], data=INFO["digest"], source=signature("cache057.py"))


def cached(role):
    folder = OUT / "learning" / role
    info = read(folder / "index.json")
    check(all(info[k] == v for k, v in binding(role).items()), "stale features")
    result = {}
    for name, sha in info["files"].items():
        f = folder / (name + ".npy")
        check(digest(f) == sha, f)
        result[name] = np.load(f, mmap_mode="c", allow_pickle=False)
    return result


@torch.no_grad()
def capture(net, pace, role, images, ids, scenes, reference=None):
    folder = OUT / "learning" / role
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "index.json"
    if marker.exists():
        cached(role)
        check(read(marker)["pixels"] == hash_array(images), "changed training input")
        print("verified", role, flush=True)
        return
    validate(images)
    n = len(images)
    arrays = {}
    start = time.monotonic()
    batch = RUN["original_batch"]
    for i in range(0, n, batch):
        with paced(pace):
            x = torch.from_numpy(images[i:i+batch]).to(DEV)
            h, z, mid, deep = full_pass(net, x)
            if reference is not None:
                check(np.array_equal(z.argmax(1).cpu().numpy(), reference[i:i+len(x)]), "fit logits")
            rows = []
            for _, _, _, ctx, _ in views(net, x, RUN["region_batch"]):
                rows.append(ctx)
            values = dict(visible=torch.cat(rows).view(len(x), K, GRID**2 - B**2, C),
                          complete=tokens(h), mid=mid, deep=deep, logits=z)
            for name, value in values.items():
                if name not in arrays:
                    arrays[name] = np.lib.format.open_memmap(
                        folder / (name + ".npy"), "w+", dtype=np.float32, shape=(n, *value.shape[1:]))
                a = value.cpu().numpy()
                check(np.isfinite(a).all(), name)
                arrays[name][i:i+len(x)] = a
        if i % (10 * batch) == 0:
            print("encode", role, i+len(x), n, "peak_C", pace.maximum, flush=True)
    for a in arrays.values():
        a.flush()
    np.save(folder / "ids.npy", ids, allow_pickle=False)
    np.save(folder / "scene.npy", scenes, allow_pickle=False)
    files = {k: digest(folder / (k + ".npy")) for k in [*arrays, "ids", "scene"]}
    write(marker, dict(**binding(role), n=n, scenes=len(set(scenes)), pixels=hash_array(images),
                       files=files, seconds=time.monotonic()-start, peak_C=pace.maximum))
    print("complete", role, n, "seconds", round(time.monotonic()-start, 1), flush=True)


def main():
    d = source()
    full, ref = load_group(d, d.clean("normal"), "normal")
    train = ref["fold"] == S["fit"]
    model = checked_model()
    pace = d.Pace()
    capture(model, pace, "fit", full[train], ref["ids"][train],
            ref["scene"][train], ref["pred"][train])
    images = d.clean(T["dev"])
    rows = d.records()[T["dev"]]
    dev_scenes = np.array([r["parent_scene"] for r in rows])
    check(len(images) == T["dev_count"] and not set(dev_scenes) & set(ref["scene"]), "dev disjoint")
    capture(model, pace, "dev", images, np.arange(len(images)), dev_scenes)


if __name__ == "__main__":
    main()
