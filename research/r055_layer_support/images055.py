"""Scene splits and normal controls. All adversarial images come from pre-existing evaluations."""

import time

import numpy as np
import torch

from screen055 import screen_sets
from source055 import Archive, P, R, TAGS, require, reader


class Images:
    def __init__(self, model):
        self.model = model
        self.data = reader()
        self.arc = Archive()
        self.weight = self.data.inventory(model)[1]["checkpoint_sha256"]
        self.normal = self.data.clean("normal")
        self.pace = self.data.Pace()
        self.cal, self.test = screen_sets(self.arc.rows["normal"])
        self.peak = 0

    def step(self):
        self.pace()
        self.start = time.monotonic()

    def pause(self):
        torch.cuda.synchronize()
        time.sleep(max(R["min_rest"], (time.monotonic() - self.start) * R["wait_factor"]))

    def load(self, tag):
        d = self.data
        if tag in ("fit", "dev", "cal17"):
            x = d.clean(tag)
            return x, dict(
                ids=np.arange(len(x)),
                scene=np.array([r["parent_scene"] for r in d.records()[tag]]),
                label=d.labels(tag),
                fold=np.full(len(x), -1),
            )
        control = tag in ("speckle", "gaussian4", "brightness")
        quant = tag.startswith("q8_")
        raw = "normal" if control else tag.removeprefix("q8_")
        if raw == "external":
            x = d.external()
        elif raw == "normal":
            x = self.normal
        else:
            require(raw in TAGS, raw)
            x = d.cached(self.model, raw, self.normal)
        meta = d.subset(self.model, raw)
        if self.model == P["model"]:
            ref = self.arc.rows[raw]
            for k in ("ids", "label", "scene", "pred", "success", "fold"):
                require(np.array_equal(meta[k], ref[k]), f"{tag} {k}")
        if quant:
            x = np.rint(x * 255) / 255
        if control:
            s = P["stress"]
            if tag == "brightness":
                x = x * s[tag]
            else:
                v = np.random.default_rng(s["seed"]).standard_normal(x.shape, dtype=np.float32)
                x = x + v * (s["gaussian_255"] / 255 if tag == "gaussian4" else s["speckle"] * x)
            x = x.clip(0, 1)
        require(x.dtype == np.float32 and x.shape == (len(meta["ids"]), 1, 128, 128), tag)
        require(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, tag)
        meta["archived_pred"] = meta.pop("pred")
        return x, meta

    def get(self, tag, group):
        x, meta = self.load(tag)
        if group == "source":
            require(np.all(meta["fold"] < 0), tag)
            return x, meta
        sel = meta["fold"] == P["folds"][group]
        return x[sel], {k: v[sel] for k, v in meta.items()}


def unpack(records, group, quick=True):
    """Split screen calibration from evaluation by scene. Keep evaluation IDs sorted."""
    if group == "screen":
        cal, review = screen_sets(records["normal"])
        records = {**records, "cal": records["normal"]}
        return {
            t: {k: v[np.isin(a["scene"], cal if t == "cal" else review)] for k, v in a.items()}
            for t, a in records.items()
        }
    require(group == "held" and "cal" in records, "calibration data missing")
    return records
