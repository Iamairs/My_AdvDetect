"""Score fixed candidates on unmodified, cached and routine inputs. Save no image features."""
import time
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from functools import lru_cache
from base048 import (OUT, MODEL, P, TAGS, data, require, prior, baseline, config, hashes,
                     inputs, classifier, blocks, tensor, arrays, to_numpy, validate_capture, q8)
from path048 import extract
from geometry048 import gaussian, centered, distances
from joint048 import fit_kernel, score_kernel, coefficients
from compare048 import allocate, fusion, linear_score, Q as COMPARISON

Q = config("confirm.yaml")
METHODS = Q["focus"] + Q["controls"]
SOURCE = hashes("confirm.yaml", "confirm048.py", "compare048.py", "compare.yaml",
                "geometry048.py", "path048.py", "path.yaml", "joint048.py", "joint.yaml")
require(Q["scale_reference"] == P["pilot_fold"] and P["ridge"] == COMPARISON["ridge"], "settings")
require(set(Q["protocols"]["confirm"]) == set(P["confirm_folds"]), "folds")
ROLES = ["normal", *TAGS, "external", "cal17", *Q["extra_controls"], *("q8_"+t for t in TAGS)]


def meta(tag):
    return dict(tag=tag, model=MODEL, source=SOURCE, weight=prior.P["weight_sha256"])


def load_result(tag):
    return data.read_pack(OUT/"confirm"/(tag+".npz"), meta(tag))


@torch.inference_mode()
def observe(net, x, pace):
    require(x.dtype == np.float32 and x.min() >= 0 and x.max() <= 1, "range")
    parts = []
    for sl in blocks(len(x), pace):
        all_layers = extract(net, tensor(x[sl]))
        parts.append(to_numpy({k: all_layers[k] for k in [*Q["features"], "logits", "pred"]}))
    return arrays(parts)


def fit_models(obs, y):
    models = {k: gaussian(obs[k], y) for k in Q["features"]}
    h = centered(obs["a_pos"], models["a_pos"])
    kernels = {m: fit_kernel(h, allocate(obs["logits"], m), y, P["ridge"]) for m in Q["kernel_modes"]}
    return models, kernels


@lru_cache(None)
def r047_model():
    # r047 disabled TF32 for fitting only. Use its parameters intact for the historical baseline.
    return data.read_pack(prior.OUT/"params.npz",
                          dict(source=prior.identity("fit.py"), weight=prior.P["weight_sha256"]))


def independent(obs, models):
    c, z = obs["pred"], obs["logits"].astype(float)
    out = {}
    for k, m in models.items():
        h = centered(obs[k], m)
        d = distances(h, m["means"], m["prec"])
        out[k+"_pred"] = d[np.arange(len(c)), c]
    old = r047_model()
    out["md"] = distances(centered(obs["b_pos"], old), old["means"], old["precision"]).min(1)
    p = coefficients(z, "ordered")
    out["gap"] = -np.diff(np.sort(z, axis=1)[:, -2:]).ravel()
    out["msp"] = 1-p[:, 0]
    m = models["a_pos"]
    h = centered(obs["a_pos"], m)
    approx = linear_score(h*p[:, :1], c, (m["means"], m["prec"]))
    out["onehot_limit"] = approx+(h*h).sum(1)*(p[:, 1:]**2).sum(1)/P["ridge"]
    return out, h


def score(obs, models, kernels, ref):
    out, h = independent(obs, models)
    f = fusion(out["a_pos_pred"], out["gap"], out["msp"], *ref)
    out.update({k: f[k] for k in ("max_z_gap", "extreme")})
    for kind, model in kernels.items():
        out[kind] = score_kernel(h, allocate(obs["logits"], kind), obs["pred"], model)
    require(set(out) == set(METHODS), "fixed candidates")
    return dict(out, pred=obs["pred"])


def pilot_pack(tag):
    return data.read_pack(OUT/"comparison"/(tag+".npz"),
                          dict(source=hashes("compare048.py", "compare.yaml", "joint048.py")))


def verify(tag, pack):
    prev = baseline(tag)
    require(np.array_equal(prev["pred"], pack["pred"]), tag)
    np.testing.assert_allclose(prev["maha"], pack["md"], rtol=2e-5, atol=2e-5)
    if tag == "normal" or tag in TAGS:
        old = pilot_pack(tag)
        sub = pack["fold"] == Q["scale_reference"]
        require(np.array_equal(old["ids"], pack["ids"][sub]), tag)
        require(np.array_equal(old["pred"], pack["pred"][sub]), tag+" pilot predictions")
        # Only full batches run with the same GPU kernel in both passes.
        indices = np.flatnonzero(sub)
        full = (indices < len(sub)//P["batch"]*P["batch"]) & (
            np.arange(len(indices)) < len(indices)//P["batch"]*P["batch"])
        for k in set(METHODS) & old.keys():
            np.testing.assert_allclose(pack[k][indices[full]], old[k][full],
                                       rtol=1e-6, atol=1e-6, err_msg=tag+" "+k)
        if not full.all():
            delta = abs(pack["ordered"][indices[~full]]-old["ordered"][~full])
            print("partial batch", tag, len(delta), float(delta.max()), flush=True)


def run():
    net, pace = classifier(), data.Pace()
    normal = data.clean("normal")
    require(np.array_equal(q8(normal), normal), "normal quantization")
    require([int(data.subset(MODEL, t)["success"].sum()) for t in TAGS] ==
            prior.P["expected_success"], "denominators")
    x, ctx = inputs("fit", normal)
    fit = observe(net, x, pace)
    del x
    models, kernels = fit_models(fit, ctx["label"])
    clean = observe(net, normal, pace)
    folds = data.subset(MODEL, "normal")["fold"]
    require(np.bincount(folds).tolist() == Q["normal_counts"], "split counts")
    pilot = pilot_pack("normal")
    require(np.all(pilot["fold"] == Q["scale_reference"]), "scale fold")
    ref = [pilot[k] for k in ("none", "gap", "msp")]
    for tag in ROLES:
        file = OUT/"confirm"/(tag+".npz")
        if file.with_suffix(".json").exists() and file.exists():
            verify(tag, load_result(tag))
            print("verified", tag, flush=True)
            continue
        start = time.perf_counter()
        x, ctx = inputs(tag, normal)
        obs = clean if tag == "normal" else observe(net, x, pace)
        pack = validate_capture(tag, ctx, score(obs, models, kernels, ref))
        verify(tag, pack)
        seconds = time.perf_counter()-start
        data.store_pack(file, pack, dict(meta(tag), seconds=seconds, peak_C=pace.maximum))
        print(tag, len(x), round(seconds, 2), "s", pace.maximum, "C", flush=True)
        del x, obs, pack
    from common import SUP
    cfg, b = data.inventory(MODEL)
    data.write(OUT/"confirm"/"inputs.json",
               dict(source=SOURCE, model=MODEL, checkpoint=cfg["checkpoint"], sha256=b["checkpoint_sha256"],
                    r047_params=data.digest(prior.OUT/"params.npz"),
                    caches=b["cache_sha256"], supplement=data.digest(SUP), split=data.P["context"][MODEL],
                    dataset=data.manifest()["dataset_version"], manifest=data.P["manifest"],
                    external=data.P["external_hash"], folds=Q["normal_counts"], methods=METHODS,
                    scales=[dict(mean=float(a.mean()), sd=float(a.std(ddof=1))) for a in
                            (np.sqrt(ref[0]), ref[1])], peak_C=pace.maximum, torch=str(torch.__version__),
                    numpy=np.__version__, gpu=torch.cuda.get_device_name(), python=sys.version))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(Q["work_threads"]):
        run()
