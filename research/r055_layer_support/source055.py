"""Read frozen features and labels. Reuse the verified r046 data reader for normal training images."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text("utf-8"))
OUT, BASE = (ROOT / P[k] for k in ("output", "archive"))
TAGS, MODEL, R = P["conditions"], P["model"], P["runtime"]


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verified(p, sha):
    require(digest(p) == sha, p)
    return p


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def arrays(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def reader():
    path = ROOT / P["data_reader"]
    verified(path / "study.py", P["study_sha256"])
    verified(path / "protocol.yaml", P["reader_config_sha256"])
    sys.path.insert(0, str(path))
    import study
    import torch

    torch.set_num_threads(R["threads"])
    study.P["thermal"] = R["thermal"].copy()
    require(study.P["manifest"] == P["manifest"] and TAGS == study.TAGS, "data identity")
    return study


class Archive:
    def __init__(self):
        a = self.meta = read(verified(BASE / "archive.json", P["archive_sha256"]))
        require(
            (a["weight"], a["data"], a["model"]) == (P["weight"], P["manifest"], MODEL), "archive"
        )
        ids = arrays(verified(BASE / "identity.npz", a["identity"]))
        self.head = ids.pop("w").astype(float), ids.pop("bias").astype(float)
        self.rows = {}
        start = 0
        for tag, item in a["tags"].items():
            end = start + item["n"]
            self.rows[tag] = {k: v[start:end] for k, v in ids.items()}
            start = end
        norm = self.rows["normal"]
        require(
            start == len(ids["ids"]) and np.array_equal(norm["ids"], np.arange(len(norm["ids"]))),
            "order",
        )
        require(np.array_equal(np.bincount(norm["fold"]), P["normal_n"]), "fold count")
        for f in range(3):
            require(
                not set(ids["scene"][ids["fold"] == f]) & set(ids["scene"][ids["fold"] != f]),
                "scene leak",
            )
        for tag, expected in zip(TAGS, P["normal_success"], strict=True):
            b = self.rows[tag]
            i = b["ids"]
            for key in ["label", "scene", "fold"]:
                require(np.array_equal(b[key], norm[key][i]), (tag, key))
            valid = (norm["pred"][i] == b["label"]) & (b["pred"] != b["label"])
            require(np.all(~b["success"] | valid) and b["success"].sum() == expected, tag)

    def load(self, tag, sel):
        file = BASE / (tag + ".npz")
        x = arrays(verified(file, self.meta["tags"][tag]["sha"]))
        cols = {k: x[k][sel].astype(float) for k in ("mid", "deep", "z")}
        ids = {k: v[sel] for k, v in self.rows[tag].items()}
        w, b = self.head
        require(np.allclose(cols["deep"] @ w.T + b, cols["z"], atol=1e-4), "readout")
        require(np.array_equal(cols["z"].argmax(1), ids["pred"]), "prediction")
        return cols, ids


def extract_fit():
    data = reader()
    import torch
    from advdetect.models.mstar import MstarResNet18

    arc = Archive()
    ck = verified(ROOT / arc.meta["checkpoint"], P["weight"])
    net = (
        MstarResNet18(torch.load(ck, map_location="cpu", weights_only=True))
        .eval()
        .requires_grad_(False)
        .to(data.DEV)
    )
    require(net.classes == arc.meta["classes"], "class order")
    require(
        np.array_equal(arc.head[0], net.backbone.fc.weight.cpu().numpy()), "classification head"
    )
    pace = data.Pace()
    OUT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for key in ("fit", "dev"):
            images = data.clean(key)
            require(len(images) == P["normal_" + key], key)
            rows = []
            for batch in torch.from_numpy(images).split(R["batch"]):
                pace()
                start = time.monotonic()
                z, maps = net.forward_with_stages(batch.to(data.DEV))
                h = [a.mean((-2, -1)) for a in maps]
                rows.append((torch.cat(h[:3], 1).cpu(), h[-1].cpu(), z.cpu()))
                time.sleep(max(R["min_rest"], (time.monotonic() - start) * R["wait_factor"]))
            item = {k: torch.cat(v).numpy() for k, v in zip(("mid", "deep", "z"), zip(*rows))}
            item["label"] = data.labels(key)
            item["scene"] = np.array([a["parent_scene"] for a in data.records()[key]])
            path = OUT / (key + ".npz")
            data.store_pack(
                path,
                item,
                dict(
                    weight=P["weight"],
                    manifest=P["manifest"],
                    tag=key,
                    source=digest(HERE / "source055.py"),
                    protocol=digest(HERE / "protocol.yaml"),
                    peak_C=pace.maximum,
                ),
            )
            print(
                key,
                len(images),
                int((item["z"].argmax(1) == item["label"]).sum()),
                pace.maximum,
                flush=True,
            )


def fit_inputs():
    result = []
    for key in ("fit", "dev"):
        doc = read(OUT / (key + ".json"))
        require(
            doc["tag"] == key and doc["weight"] == P["weight"] and doc["manifest"] == P["manifest"],
            key,
        )
        result.append(arrays(verified(OUT / (key + ".npz"), doc["sha256"])))
    require(not set(result[0]["scene"]) & set(result[1]["scene"]), "fit/dev split")
    return result


if __name__ == "__main__":
    extract_fit()
