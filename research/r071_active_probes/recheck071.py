"""Replay first-seed frozen resampling to split detection by classification recovery.

The labels only describe subsets after scoring. This pass cannot update or replace any score.
"""

import time

import numpy as np
import pandas as pd
import torch

from base071 import (
    T,
    EPS,
    DEV,
    R,
    OUT,
    check,
    read,
    write,
    digest,
    setup,
    checked_model,
    hash_array,
    paced,
    view_features,
)
from probes071 import proj_draws
from stages071 import prepared, input_for, result_path, load_result, ensure_frozen
from base057 import source
from analyze071 import REPORT, DIRECT, auc


@torch.inference_mode()
def predict(net, det, x, pace):
    blocks = []
    for i in range(0, len(x), R["chunk"]):
        with paced(pace):
            h = torch.from_numpy(np.ascontiguousarray(x[i : i + R["chunk"]])).to(DEV)
            batch = len(h)
            if batch < R["chunk"]:
                h = torch.cat((h, h[-1:].expand(R["chunk"] - batch, -1, -1, -1)))
            _, features = net.forward_with_stages(h)
            unperturbed = features[-1].mean((-1, -2))
            images, _ = proj_draws(h, det.nets["proj"], det.g["proj"])
            logits, rep = view_features(net, images)
            rms = (images - h[:, None]).square().flatten(2).mean(-1).sqrt()
            uniform, _ = proj_draws(h, det.nets["proj"], det.g["proj"], True)
            u_rms = (uniform - h[:, None]).square().flatten(2).mean(-1).sqrt()
            # Independent check of the distance and finite-K correction, in double precision.
            y = rep.cpu().numpy().astype(float)
            f = unperturbed.cpu().numpy().astype(float)
            k = y.shape[1]
            d = np.square(f - y.mean(1)).mean(1)
            v = np.square(y - y.mean(1, keepdims=True)).sum(1).mean(-1) / (k - 1)
            score = np.log(d + EPS) - np.log((1 + 1 / k) * v + EPS)
            out = dict(
                predictions=logits.argmax(-1).cpu().numpy(),
                avg_pred=logits.mean(1).argmax(-1).cpu().numpy(),
                distance=d,
                spread=v,
                score=score,
                rms=rms.square().mean(1).sqrt().cpu().numpy(),
                uniform_rms=u_rms.square().mean(1).sqrt().cpu().numpy(),
            )
            blocks.append({k: v[:batch] for k, v in out.items()})
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def run():
    seed = T["seeds"][0]
    setup(seed)
    lock = ensure_frozen(seed, evaluation=True)
    d, net = source(), checked_model()
    det = prepared(net, seed)
    n = d.clean("normal")
    pace = d.Pace()
    limit = lock["limits"]["cal_main"]
    rows, errors = [], {}
    control = load_result(seed, "normal")
    folder = OUT / "recovery_diagnostic"
    folder.mkdir(exist_ok=True, parents=True)
    for key in ["normal", *DIRECT, "vgg19__pgd_4_255", "vit_tiny_patch16__pgd_4_255"]:
        tick = time.monotonic()
        original = load_result(seed, key)
        meta = read(result_path(seed, key).with_suffix(".json"))
        x, labels, _ = input_for(d, n, key)
        chosen = np.isin(labels["ids"], original["ids"])
        x = x[chosen]
        check(hash_array(x) == meta["pixels"], "pixel pairing")
        out = predict(net, det, x, pace)
        np.testing.assert_allclose(out["score"], original["proj"], rtol=3e-5, atol=5e-5)
        np.testing.assert_allclose(out["distance"], original["proj_raw"], rtol=3e-5, atol=2e-8)
        np.testing.assert_allclose(out["spread"], original["proj_spread"], rtol=3e-5, atol=2e-8)
        np.testing.assert_allclose(out["rms"], original["proj_rms"], rtol=2e-5, atol=2e-7)
        errors[key] = float(np.abs(out["score"] - original["proj"]).max())
        y, z = original["label"], original["pred"]
        hits = original["proj"] > limit["proj"]
        check(np.array_equal(hits, out["score"] > limit["proj"]), "decision replay")
        changed = (out["predictions"] != z[:, None]).sum(1)
        restored = (out["predictions"] == y[:, None]).sum(1)
        avg_ok = out["avg_pred"] == y
        detail = folder / (key + ".npz")
        np.savez_compressed(
            detail,
            ids=original["ids"],
            label=y,
            initial=z,
            restored=restored,
            changed=changed,
            hit=hits,
            **out,
        )
        where = {
            "all": np.ones(len(x), bool),
            "unchanged": changed == 0,
            "changed": changed > 0,
            "none_correct": restored == 0,
            "some_correct": restored > 0,
            "mean_wrong": ~avg_ok,
            "mean_correct": avg_ok,
        }
        for name, take in where.items():
            sub = int(take.sum())
            if not sub:
                continue
            rows.append(
                dict(
                    group=key,
                    subset=name,
                    n=sub,
                    k=int(hits[take].sum()),
                    rate=hits[take].mean(),
                    never_change=int((changed[take] == 0).sum()),
                    change_any=int((changed[take] > 0).sum()),
                    no_recovery=int((restored[take] == 0).sum()),
                    avg_correct=int(avg_ok[take].sum()),
                    rms=float(out["rms"][take].mean()),
                    uniform_rms=float(out["uniform_rms"][take].mean()),
                    auc=auc(original["proj"][take], control["proj"]) if key != "normal" else None,
                )
            )
        print(
            key,
            "n",
            len(x),
            "no change",
            int((changed == 0).sum()),
            "detected",
            int((hits & (changed == 0)).sum()),
            "peak",
            pace.maximum,
            "seconds",
            round(time.monotonic() - tick, 1),
            flush=True,
        )
    df = pd.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT / "recovery.csv", index=False, encoding="utf-8", float_format="%.12g")
    write(
        REPORT / "recovery.json",
        dict(
            max_error=errors,
            peak=pace.maximum,
            reference=digest(OUT / "frozen.json"),
            output=digest(REPORT / "recovery.csv"),
            files={p.name: digest(p) for p in sorted(folder.glob("*.npz"))},
        ),
    )


if __name__ == "__main__":
    run()
