"""Pre-registered stop before scoring any detection images."""
import time

import numpy as np
import pandas as pd
import torch

from fit060 import META, inputs, reload
from likelihood060 import compare, pair_nll
from model060 import (
    DEV, E, INFO, OUT, V, check, checked_model, descriptors, digest, fixed, observe, paced,
    read, setup, shuffled, signature, source, write,
)

FOLDER = OUT / "development"
DECISION = FOLDER / "decision.json"
SCORES = FOLDER / "responses.npz"


def identity():
    return signature("fit060.py", "likelihood060.py", "dev060.py")


@torch.no_grad()
def forward(x, net, head, pace):
    """Inputs to the head consist solely of the hidden-both features and the masks."""
    blocks = []
    for images in x.split(E["batch"]):
        with paced(pace):
            mask = fixed(len(images), DEV)
            h, z0, y = observe(net, images, mask)
            f = descriptors(h, mask)
            mean, cov = head(h, mask)
            amean, acov = head(h, shuffled(mask))
            row = dict(target=y, z0=z0, features=f, mean=mean, cov=cov, alt_mean=amean, alt_cov=acov)
            blocks.append({k: v.cpu().numpy().astype(float) for k, v in row.items()})
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def scene_resample(delta, scene):
    _, group = np.unique(scene, return_inverse=True)
    n = len(np.unique(scene))
    runs = np.random.default_rng(V["seed"]).integers(0, n, (V["bootstrap"], n))
    means = np.bincount(group, weights=delta)[runs].sum(1) / np.bincount(group)[runs].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize(versions, ids, scene):
    losses = {key: pair_nll(p).mean(1) for key, p in versions.items()}
    each = pd.DataFrame(dict(ids=ids, scene=scene, **losses))
    rows = []
    for name, values in losses.items():
        a = versions[name]
        err, std, rho = a[..., :2], a[..., 2:4], a[..., 4]
        z = err / std
        delta = losses[V["primary"]]-values
        lo, hi = scene_resample(delta, scene)
        rows.append(dict(method=name, mean_pair_nll=values.mean(), median=np.median(values),
                         response_rmse=np.sqrt(np.mean(err**2)), std_mean=std.mean(),
                         within_one=(np.abs(z) <= 1).mean(), within_two=(np.abs(z) <= 2).mean(),
                         rho_mean=rho.mean(), rho_sd=rho.std(),
                         rho_empirical=np.corrcoef(z.reshape(-1, 2).T)[0, 1],
                         main_minus_control=delta.mean(), lo=lo, hi=hi,
                         main_lower=int((delta < 0).sum()), n=len(values)))
    summary = pd.DataFrame(rows)
    check(np.isfinite(summary.drop(columns="method").to_numpy()).all(), "finite")
    means = summary.set_index("method")[V["metric"]].to_dict()
    passed = {k: means[V["primary"]] < means[k] for k in V["require_better"]}
    return each, summary, passed


def gate():
    record = read(DECISION)
    check(record["code"] == identity() and record["trained"] == digest(META), "change after validation")
    check(record["responses"] == digest(SCORES), "dev records")
    check(record["go"] and all(record["comparisons"].values()), "ordinary gate failed")
    return record


def main():
    setup()
    t0 = time.monotonic()
    d = source()
    net, pace = checked_model(), d.Pace()
    head, ref, meta = reload(net)
    x, rec = inputs(d, "dev")
    check(not set(rec["scene"]) & set(meta["train"]["scene"]), "development leakage")
    values = forward(x, net, head, pace)
    all_pairs = compare(values["target"], values["features"], values, ref)
    check(set(all_pairs) == {V["primary"], *V["require_better"], *V["reference"]}, "controls")
    per, report, passed = summarize(all_pairs, rec["ids"], rec["scene"])
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORES, **values, **{"pair_"+k: v for k, v in all_pairs.items()},
                        ids=rec["ids"], scene=rec["scene"])
    per.to_csv(FOLDER / "per_image.csv", encoding="utf-8", index=False)
    report.to_csv(FOLDER / "summary.csv", encoding="utf-8", index=False)
    write(DECISION, dict(code=identity(), data=rec, weight=INFO["weight"], trained=digest(META),
                         comparisons=passed, go=all(passed.values()), seconds=time.monotonic()-t0,
                         responses=digest(SCORES), summary=digest(FOLDER/"summary.csv"),
                         peak=pace.maximum))
    print("held-out ordinary", len(x), "scenes", rec["nscenes"])
    print(report.round(6).to_string(index=False))
    print("gate", passed, "go", all(passed.values()), flush=True)


if __name__ == "__main__":
    main()
