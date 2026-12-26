"""Compare PID and cross-render support to using either model by itself."""

import argparse
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from source055 import OUT, TAGS, P, arrays, verified, read, require, digest, HERE
from render055 import C, location
from images055 import unpack
from screen055 import competitor, metrics


def load(model, group, tag):
    file = location(model, group, tag)
    meta = read(file.with_suffix(".json"))
    require(meta["model"] == model and meta["tag"] == tag and meta["group"] == group, "pack ID")
    require(all(digest(HERE / k) == v for k, v in meta["source"].items()), "code binding")
    require(
        meta["sqrt"] == C["models"][model]["weight"] and meta["manifest"] == P["manifest"],
        "mapping",
    )
    return {
        k: (v.astype(float) if v.dtype.kind == "f" else v)
        for k, v in arrays(verified(file, meta["sha256"])).items()
    }


def center(x):
    return x - x.mean(1, keepdims=True)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), C["numeric_floor"])


def pid(z, aux):
    y = z.argmax(1)
    i = np.arange(len(z))
    return -log_softmax(aux, axis=1)[i, y]


class Transfer:
    def __init__(self, fit):
        self.norm = StandardScaler().fit(fit["root_deep"])
        a = self.norm.transform(fit["root_deep"])
        self.features = Ridge(alpha=C["ridge"]).fit(a, fit["deep"])
        self.logits = Ridge(alpha=C["ridge"]).fit(a, fit["z"])

    def scores(self, a):
        x = self.norm.transform(a["root_deep"])
        f = self.features.predict(x)
        h = a["deep"]
        y = a["pred"]
        z, p, q = a["z"], a["root_z"], a["linear_z"]
        predictions = self.logits.predict(x)
        return dict(
            support=pid(z, p),
            linear_pid=pid(z, q),
            self=pid(z, z),
            reversed=pid(p, z),
            regression_pid=pid(z, predictions),
            centered_logit=((center(z) - center(p)) ** 2).mean(1),
            logit_direction=1 - (unit(center(z)) * unit(center(p))).sum(1),
            linear_direction=1 - (unit(center(z)) * unit(center(q))).sum(1),
            logit_regression=((center(z) - center(predictions)) ** 2).mean(1),
            feature_transfer=((h - f) ** 2).mean(1),
            normalized_transfer=1 - (unit(h) * unit(f)).sum(1),
            binary=(p.argmax(1) != y).astype(float),
            root_confidence=pid(p, p),
        )


def run(model, group):
    train = load(model, "source", "fit")
    candidate = Transfer(train)
    tags = ["normal", "external", *TAGS]
    if group == "held":
        tags += ["gaussian4", "speckle", "brightness", "q8_cw", "q8_deepfool"]
    packs = {t: load(model, group, t) for t in tags}
    if group == "held":
        packs["cal"] = load(model, "calibration", "normal")
    entries = unpack(packs, group)
    score = {k: candidate.scores(a) for k, a in entries.items()}
    rows = []
    for tag, x in entries.items():
        use = x["success"] if tag in TAGS else np.ones(len(x["label"]), bool)
        for name in ("z", "root_z", "linear_z"):
            pred = x[name].argmax(1)
            rows.append(
                dict(
                    tag=tag,
                    network=name,
                    n=len(pred),
                    pos=use.sum(),
                    accuracy=np.mean(pred == x["label"]),
                    accuracy_used=np.mean((pred == x["label"])[use]),
                    agreement=np.mean((pred == x["pred"])[use]),
                )
            )
    df, summary = metrics(score, entries)
    info = pd.DataFrame(rows)
    path = OUT / "render" / model
    for k, v in [("metrics", df), ("summary", summary.reset_index()), ("accuracy", info)]:
        v.to_csv(path / (group + "_" + k + ".csv"), index=False, encoding="utf-8")
    print(model, group)
    print((100 * summary).round(2).to_string())
    print("accuracy on normal or on main classifier failures")
    print(
        (100 * info.pivot(index="tag", columns="network", values="accuracy_used"))
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(C["models"]))
    parser.add_argument("group", choices=["screen", "held"])
    args = parser.parse_args()
    run(args.model, args.group)
