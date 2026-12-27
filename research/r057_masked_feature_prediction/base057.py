"""Read the r056 inputs after a project relocation, keeping every stored identity intact."""
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research/r056_dynamic_stability"), str(ROOT / "src"), str(ROOT)]
from base056 import check, digest, hash_array, read, write, reader, validate, paced, R
from capture056 import check_source, inputs, NET, TAGS
from advdetect.datasets.phoenix import read_display_amplitude
from advdetect.datasets.mstar_display import amplitude_to_gray
from advdetect.models.mstar import MstarResNet18

P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
PRIOR = ROOT / P["archive"]
RUN = P["runtime"]
S = P["split"]
M = P["mask"]
T = P["training"]
EVAL = P["evaluation"]
DEV = "cuda"
ORIGINAL = PRIOR / "inputs.json"
PREV = PRIOR / "detectors/l1_l2/pooled.json"
check(NET == P["model"] and TAGS == P["conditions"], "reference model or conditions")
check(digest(ORIGINAL) == P["identity"] and digest(PREV) == P["dss_head"], "reference hashes")
INFO = read(ORIGINAL)
HEAD = read(PREV)
check(HEAD["weight"] == INFO["weight"] and HEAD["dataset"] == INFO["digest"], "reference")
R.update(RUN)


def signature(*extra):
    return {n: digest(HERE / n) for n in ("protocol.yaml", "base057.py", "blocks057.py", *extra)}


def checked_model():
    path = (ROOT / INFO["checkpoint"].replace(chr(92), "/")).resolve()
    check(path.is_relative_to(ROOT) and digest(path) == INFO["weight"], "model identity")
    model = MstarResNet18(torch.load(path, map_location="cpu", weights_only=True))
    check(model.classes == INFO["classes"], "label order")
    return model.eval().requires_grad_(False).to(DEV)


class Local:
    """The old dump uses an absolute checkpoint location. Resolve only its verified local copy."""
    def __init__(self):
        self.archive = reader()
        self.ROOT = ROOT

    def __getattr__(self, name):
        return getattr(self.archive, name)

    def inventory(self, model):
        cfg, binding = self.archive.inventory(model)
        path = Path(INFO["checkpoint"].replace(chr(92), "/"))
        tail = Path(cfg["checkpoint"].replace(chr(92), "/")).parts[-len(path.parts):]
        check(tail == path.parts and binding["checkpoint_sha256"] == INFO["weight"], "relocation")
        return {**cfg, "checkpoint": str(path)}, binding

    def external(self):
        # r041's old transfer audit uses absolute keys. Decode the same chips locally
        # and require a byte-for-byte match against the entire archived tensor below.
        path = ROOT / "research/r041_aspect_evidence/extension.yaml"
        folder = ROOT / yaml.safe_load(path.read_text(encoding="utf-8"))["external"]["root"]
        spec = self.manifest()
        size = (spec["image_size"],) * 2
        chips = []
        for row in self.external_records():
            p = folder / row["group"] / "raw/test" / row["file"]
            x = read_display_amplitude(self.checked(p, row["digest"]))
            y = amplitude_to_gray(x, spec["display_bounds"], spec["gray_representation"])
            chip = Image.fromarray(np.rint(y * 255).astype(np.uint8))
            chips.append(np.asarray(chip.resize(size, Image.Resampling.LANCZOS)))
        return np.stack(chips).astype(np.float32)[:, None] / 255


@lru_cache(None)
def source():
    for loc, value in P["bind"].items():
        check(digest(ROOT / loc) == value, loc)
    d = Local()
    check(check_source(d) == INFO, "input inventory differs")
    n = d.subset(NET, "normal")
    check(np.array_equal(np.bincount(n["fold"]), S["counts"]), "split")
    scenes = [set(n["scene"][n["fold"] == k]) for k in range(3)]
    check(sum(map(len, scenes)) == len(set.union(*scenes)), "overlapping parent scenes")
    check(set((S["fit"], S["calibration"], S["test"])) == {0, 1, 2}, "roles")
    return d


def reference(tag):
    p = PRIOR / "tracks/signed" / (tag + ".npz")
    meta = read(p.with_suffix(".json"))
    check(meta["tag"] == tag and meta["sha256"] == HEAD["input_packs"][tag], tag)
    check(digest(p) == meta["sha256"] and meta["classifier"] == INFO["weight"], p)
    with np.load(p, allow_pickle=False) as f:
        return dict(f), meta["pixels"]


def load_group(d, normal, tag):
    x, keys, _ = inputs(d, normal, tag)
    ref, sha = reference(tag)
    check(hash_array(x) == sha, (tag, "images"))
    for field in ("ids", "scene", "label", "fold", "archived_pred"):
        check(np.array_equal(keys[field], ref[field]), (tag, field))
    if tag in TAGS:
        check(np.array_equal(keys["success"], ref["historical_success"]), "historical successes")
        check(np.array_equal(ref["success"], keys["success"] & (ref["pred"] != ref["label"])), tag)
        check((ref["success"] & (ref["fold"] == S["test"])).sum() == P["success"][TAGS.index(tag)], tag)
    return x, ref


def main():
    d = source()
    checked_model()
    normal = d.clean("normal")
    validate(normal)
    info = dict(inputs=INFO, source=signature(), device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), numpy=np.__version__, python=sys.version, groups={})
    for tag in ("normal", *TAGS, *P["controls"]):
        x, a = load_group(d, normal, tag)
        ix = a["fold"] == S["test"]
        info["groups"][tag] = dict(n=len(x), test=int(ix.sum()), pixels=hash_array(x),
                                   success=int(a["success"][ix].sum()), scenes=len(set(a["scene"][ix])))
        print("verified", tag, len(x), ix.sum(), a["success"][ix].sum(), flush=True)
    write(OUT / "inputs.json", info)


if __name__ == "__main__":
    main()
