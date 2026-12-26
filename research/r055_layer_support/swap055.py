"""Swap normal calibration and evaluation scenes. Preserve the primary pair and scoring rule."""

import hashlib
import numpy as np
import pandas as pd
import torch
import yaml

from images055 import Images
from source055 import HERE, OUT, P, TAGS, R, digest, require, read, verified, arrays
from report055 import align, readouts, save, KEY
from screen055 import metrics, threshold
from path055 import scale_on_normal
from validate055 import V, read_result, signature

S = yaml.safe_load((HERE / "swap.yaml").read_text("utf-8"))
M, B = S["main"], S["aux"]
D = OUT / "reverse"


def plan():
    yield M, ["external", *TAGS]
    for src in S["transfer_sources"]:
        yield src, TAGS[:6]


def expected(src, tag):
    return dict(
        saved_for=src,
        tag=tag,
        weights=V["weights"],
        config=digest(HERE / "swap.yaml"),
        program=digest(HERE / "swap055.py"),
        parent=signature(),
        fold=P["folds"][S["new_fold"]],
    )


def load(src, tag):
    path = D / src / (tag + ".npz")
    info = read(path.with_suffix(".json"))
    require(all(info[k] == v for k, v in expected(src, tag).items()), "stale reverse file")
    return arrays(verified(path, info["sha256"]))


@torch.inference_mode()
def capture():
    require([M, B] == V["main_pair"], "fixed pair")
    im = Images(M)
    net = {k: im.data.classifier(k) for k in [M, B, *S["transfer_sources"]]}
    for k, v in net.items():
        require(im.data.inventory(k)[1]["checkpoint_sha256"] == V["weights"][k], k)
        require(v.classes == im.arc.meta["classes"], "class order")
    for src, tags in plan():
        im.model = src
        im.weight = V["weights"][src]
        for t in tags:
            path = D / src / (t + ".npz")
            if path.exists() and path.with_suffix(".json").exists():
                load(src, t)
                continue
            x, a = im.get(t, S["new_fold"])
            vals = {k: [] for k in [M, B, src]}
            for batch in torch.from_numpy(x).split(R["batch"]):
                im.step()
                batch = batch.to(im.data.DEV)
                for k in vals:
                    vals[k].append(net[k](batch).cpu())
                im.pause()
            vals = {k: torch.cat(v).numpy() for k, v in vals.items()}
            require(all(np.isfinite(v).all() for v in vals.values()), t)
            pred = vals[src].argmax(1)
            changed = int((pred != a["archived_pred"]).sum())
            if t not in TAGS[-2:]:
                require(changed == 0, "different source predictions")
            if t in TAGS:
                a["historical_success"] = a["success"].copy()
                a["success"] &= pred != a["label"]
                require(np.all(pred[a["success"]] == a["archived_pred"][a["success"]]), t)
            source = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
            doc = dict(**expected(src, t), images=source, peak_C=im.pace.maximum, changed=changed)
            im.data.store_pack(path, {**a, **vals, "pred": pred}, doc)
            print(src, t, len(pred), changed, im.pace.maximum, flush=True)


def report():
    f = read_result(M, "fit")
    ratio = scale_on_normal(f[M], f[B])
    data = {
        "cal": read_result(M, "normal"),
        "normal": read_result(M, "cal"),
        **{t: load(M, t) for t in ["external", *TAGS]},
    }
    cal, n = data["cal"], data["normal"]
    require(np.all(cal["fold"] == P["folds"][S["old_fold"]]), "wrong threshold fold")
    require(not set(n["scene"]) & set(cal["scene"]), "overlap")
    require(set(data["external"]["scene"]) <= set(n["scene"]), "external fold")
    for t in TAGS:
        a = data[t]
        i = align(n, a)
        require(np.all((n["pred"][i] == a["label"])[a["success"]]), "normal errors")

    def chosen(a):
        all_values = readouts(a[M], a[B], ratio)
        return {k: all_values[k] for k in S["comparators"]}

    raw = {t: chosen(a) for t, a in data.items()}
    df, s = metrics(raw, data)
    save("reverse", df)
    rows = []
    for src in S["transfer_sources"]:
        for t in TAGS[:6]:
            a = load(src, t)
            i = align(n, a)
            pred = a[M].argmax(1)
            keep = a["success"] & (n["pred"][i] == a["label"]) & (pred != a["label"])
            same = keep & (pred == a[B].argmax(1))
            for k, v in chosen(a).items():
                flagged = v > threshold(raw["cal"][k])
                rows.append(
                    dict(
                        source=src,
                        tag=t,
                        method=k,
                        n=keep.sum(),
                        tp=flagged[keep].sum(),
                        same=same.sum(),
                        same_tp=flagged[same].sum(),
                        tpr=flagged[keep].mean(),
                    )
                )
    x = pd.DataFrame(rows)
    save("reverse_transfer", x)
    summary = s.join(x.groupby(["method", "source"]).tpr.mean().unstack())
    save("reverse_summary", summary.reset_index())
    print("normal, external", len(n["ids"]), len(data["external"]["ids"]))
    print((summary * 100).round(2).to_string())
    print(df[df.method == KEY][["tag", "n", "tp", "tpr"]].to_string(index=False))


if __name__ == "__main__":
    capture()
    report()
