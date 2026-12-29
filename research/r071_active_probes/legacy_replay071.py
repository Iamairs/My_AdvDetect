"""历史设置重放 2,425 张正常图，再独立检查 r071 每组五张图的检测分数。"""

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import legacy071 as l
from legacy071 import a, z, check, digest, read, write, C, SEED, MODEL, OUT, STATE, LOCK
from research.r015_sar_benchmark.comparison import FeatureView

REPLAY = OUT / "replay.json"


def archived_normals(d, normal, enc, pace, gallery, assets):
    # These scores only test that the original galleries were restored correctly.
    # They are never mixed with the r071 scores or used to select a cutoff.
    src = d.records()["normal"]
    check(len(src) == len(normal) == 2425, "original evaluation order")
    angle = l.azimuths(d, src)
    obs = l.capture(enc, normal, pace, archived=True)
    restored = gallery.score(obs, angle)
    pred = obs[0].argmax(1).numpy()
    raw, _, levels = l.capture(enc, normal, pace, archived=True, batch=C["historical_aspect_batch"])
    check(np.array_equal(pred, raw.argmax(1).numpy()), "legacy capture predictions")
    head = gallery.head[""]
    restored["aspect"] = head.score_coordinates(
        l.coordinates(head, levels), raw.argmax(1), torch.from_numpy(l.bins(angle))
    ).numpy()
    ref = {}
    with np.load(l.CS / "clean_scores.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(pred, f["predictions"])
        np.testing.assert_array_equal(d.labels("normal"), f["labels"])
        ref["csrd"] = f["CSRD"]
    with np.load(l.AS / f"{MODEL}_scores.npz", allow_pickle=False) as f:
        ref["aspect"] = f["normal_Aspect-Subspace"]
    with np.load(l.HEAD / "normal_state.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(pred, f["predictions"])
        np.testing.assert_array_equal(l.bins(angle), f["bins"])
        np.testing.assert_allclose(ref["aspect"], f["scores"], **C["restoration"])
    p = assets.CACHE / f"{MODEL}_evaluation.npz"
    check(digest(p) == read(assets.OUT / "checks.json")[p.name], p)
    with np.load(p, allow_pickle=False) as f:
        check(str(f["freeze"]) == assets.CFG["freeze_hash"] and f["roles"][0] == "normal", "archive")
        np.testing.assert_array_equal(f["scene"], [r["parent_scene"] for r in src])
        np.testing.assert_array_equal(f["label"], d.labels("normal"))
        np.testing.assert_allclose(f["az"], angle, atol=1e-6)
        np.testing.assert_array_equal(f["predictions"][0], pred)
        ref["aspect_soft"] = f["layer_soft"][0]
    result = {}
    for k in l.FULL:
        err = float(np.max(np.abs(ref[k] - restored[k])))
        print("Archived normals", k, len(pred), err, flush=True)
        np.testing.assert_allclose(restored[k], ref[k], **C["restoration"])
        result[k] = err
    return dict(n=len(pred), maximum_error=result)


def coverage(d, assets, normal, target):
    # Geometry for the Top-1 case, which needs the true aspect. The 32nd angle is
    # measured from the same 5-degree bin centre as in the detector.
    src, bank = l.old_normal(assets)
    train = sorted(
        (r for r in d.manifest()["records"] if r["model_split"] == "train"), key=lambda r: r["output"]
    )
    labels = np.array([d.manifest()["class_to_index"][r["class"]] for r in train])
    ix = z.split(d)["fit"]
    small = l.azimuths(d, [d.records()["fit"][i] for i in ix])
    y = d.labels("fit")[ix]
    limit = C["aspect_config"]["reference_count"]
    views = {}
    for k, angles, classes in (
        ("aspect", src["train_angle"], labels),
        ("aspect_512", small, y),
        ("aspect_soft", bank["az"], bank["groups"]),
        ("aspect_soft_512", small, target["soft"]["groups"].numpy()),
    ):
        distance = []
        for pred, b in zip(normal["pred"], l.bins(normal["az"]), strict=True):
            delta = np.abs((angles[classes == pred] - b * l.GRID + 180) % 360 - 180)
            distance.append(np.sort(delta)[:limit])
        dist = np.array(distance)
        # The soft variant also considers a second class. Its support here refers to the first only.
        views[k] = dict(
            n=len(dist),
            q50=float(np.median(dist[:, -1])),
            q90=float(np.quantile(dist[:, -1], 0.90)),
            within10=float(np.median((dist <= 10).sum(1))),
            over90=int((dist[:, -1] > 90).sum()),
        )
    print("32nd-nearest reference, degrees", views, flush=True)
    return views


def csrd_direct(head, features, pred):
    # Recompute the same constrained minimum, then evaluate the squared residual
    # explicitly instead of using the expanded quadratic expression.
    value = head.embed(features)
    refs = head.banks[pred]
    linear = (refs @ value.unsqueeze(-1)).squeeze(-1) / value.shape[1]
    _, w, gap, _ = head.solver.value(head.gram[pred], linear, value.square().mean(1), pred)
    check(float(gap.max()) <= head.config["gap_tolerance"], "QP gap")
    check(w.min() >= 0 and torch.allclose(w.sum(1), torch.ones_like(w[:, 0])), "convex weights")
    residual = (w[:, :, None] * refs).sum(1) - value
    return (residual.square().mean(1) + head.config["eta"] * w.square().sum(1)).numpy()


def early_direct(head, layers, pred, angle):
    values = np.column_stack(
        [
            ((v.astype(float) - getattr(head, f"mean_{j}").numpy()) @ getattr(head, f"basis_{j}").numpy())
            / getattr(head, f"std_{j}").numpy()
            for j, v in enumerate(layers)
        ]
    )
    rows = []
    for x, c, bin_id in zip(values, pred, l.bins(angle), strict=True):
        delta = x - head.means[c, bin_id].numpy()
        basis = head.bases[c, bin_id].numpy()
        projections = delta @ basis
        remainder = delta - basis @ projections
        allowed = head.parallel_sigma * head.sigmas[c, bin_id].numpy()
        excess = np.maximum(0, np.abs(projections) - allowed)
        rows.append((remainder @ remainder + excess @ excess) / len(x))
    return np.asarray(rows)


@torch.inference_mode()
def sample_replay(d, normal, net, pace, gallery, cfg, info, panel, observed, limits):
    feature_cfg = cfg["features"][MODEL]
    view = FeatureView(net, feature_cfg)
    verify = C["verification"]
    errors = {k: 0.0 for k in l.NAMES}
    alarms = 0
    samples = 0
    inspected = 0
    for tag, p in panel.items():
        if tag in ("cal", "cal17"):
            x = z.load_clean(d, tag)[0].cpu().numpy()
        else:
            x = l.matched(d, normal, tag, p)
        v = observed[tag]
        check(z.hash_array(x) == read(l.path(tag).with_suffix(".json"))["pixels"], (tag, "replay pixels"))
        # Keep the original row count of a forward pass and use independent hooks.
        ix = np.linspace(0, len(x) - 1, verify["per_group"], dtype=int)
        check(len(ix) <= l.BATCH and len(set(ix)) == len(ix), "sample size")
        with z.paced(pace):
            batch = torch.from_numpy(x[np.pad(ix, (0, l.BATCH - len(ix)), mode="edge")]).to(z.DEV)
            raw, ft = view.capture(batch, feature_cfg["stages"] + info["taps"])
            pred = raw[: len(ix)].argmax(1).cpu()
            np.testing.assert_array_equal(pred.numpy(), v["pred"][ix])
            features = [
                torch.nn.functional.adaptive_avg_pool2d(ft[k], 1)[: len(ix)].flatten(1).cpu()
                for k in feature_cfg["stages"]
            ]
            layers = [ft[k][: len(ix)].mean((-2, -1)).cpu().numpy() for k in info["taps"]]
            logits = raw[: len(ix)].cpu().numpy()
        angle = v["az"][ix]
        samples += len(ix)
        recalc = {}
        for s in ("_512",) if tag == "cal17" else ("", "_512"):
            recalc["csrd" + s] = csrd_direct(gallery.csrd[s], features, pred)
            recalc["aspect" + s] = early_direct(gallery.head[s], layers, pred.numpy(), angle)
            recalc["aspect_soft" + s] = gallery.thesis.scores(gallery.banks[s], layers, logits, angle)[
                "layer_soft"
            ]
        for k, val in recalc.items():
            inspected += len(ix)
            base = v[k][ix]
            errors[k] = max(errors[k], float(np.abs(base - val).max()))
            np.testing.assert_allclose(val, base, rtol=verify["rtol"], atol=verify["atol"])
            if tag not in ("cal", "cal17"):
                for cut in limits.values():
                    if k in cut:
                        np.testing.assert_array_equal(val > cut[k], base > cut[k])
                        alarms += len(val)
        print("Rechecked", tag, len(ix), "peak", pace.maximum, flush=True)
    return dict(samples=samples, scores=inspected, decisions=alarms, maximum_error=errors)


def main():
    from base057 import source

    cfg, info = l.original_sources()
    lock = l.frozen()
    d = source()
    module, assets, geometry = l.weighted_module()
    state = torch.load(STATE, map_location="cpu", weights_only=True)
    gallery = l.Gallery(cfg, state, module, assets, geometry)
    pace = d.Pace()
    net = z.checked_model()
    normal = d.clean("normal")
    panel = a.available(SEED, False)
    observed = {t: l.load_group(t, p) for t, p in panel.items()}
    prior = archived_normals(d, normal, l.encoder(net, cfg, info), pace, gallery, assets)
    support = coverage(d, assets, observed["normal"], state)
    replay = sample_replay(d, normal, net, pace, gallery, cfg, info, panel, observed, lock["limits"])
    write(
        REPLAY,
        dict(
            archive=prior,
            coverage=support,
            replay=replay,
            peak=pace.maximum,
            at=l.stamp(),
            source=digest(l.HERE / "legacy_replay071.py"),
            gallery=digest(LOCK),
            observations={t: digest(l.path(t)) for t in panel},
        ),
    )
    print("Verified", replay, flush=True)


if __name__ == "__main__":
    z.setup(SEED)
    with threadpool_limits(1, user_api="blas"):
        main()
