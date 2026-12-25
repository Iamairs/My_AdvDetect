"""Score untouched single chips. Optional paired statistics are computed *after* scoring."""
import time
import sys

import numpy as np
import torch

from experiment import (OUT, ROOT, P, DEV, MODEL, TAGS, data, classifier, require, tensor, sections,
                        to_numpy, arrays, identity)
from methods import S, forward, single_scores, phase, energy, hf_fraction

C = P["controls"]
ORDINARY = ["brightness", "gaussian4", "speckle", "quantize7"]


def ordinary(x, role):
    if role == "brightness":
        return (x * C["gain"]).clip(0, 1)
    if role == "quantize7":
        return np.rint(x * C["levels"]) / C["levels"]
    rng = np.random.default_rng(C["seed"] + ORDINARY.index(role))
    noise = rng.standard_normal(x.shape, dtype=np.float32)
    sigma = x * C["speckle_sd"] if role == "speckle" else C["gaussian_sd_255"] / 255
    return (x + sigma * noise).clip(0, 1)


def q8(x):
    return np.rint(x * 255) / 255


def phase_control(delta, clean, rng):
    # Preserve the spectrum before clipping, then remeasure actual RMS and frequency content.
    f = torch.fft.rfft2(delta)
    u = torch.fft.rfft2(torch.randn(delta.shape, device=delta.device, generator=rng))
    u = u / u.abs().clamp_min(1e-15)
    u[:, :, 0, 0] = 1
    alt = torch.fft.irfft2(f * u, s=delta.shape[-2:])
    return (clean + alt).clamp(0, 1)


def paired(x, clean, template, rng):
    delta = x - clean
    control = phase_control(delta, clean, rng)
    alt = control - clean
    def score(t):
        return (phase(t, S["primary"]).double() * template).sum((1, 2))
    def rms(t):
        return t.square().mean((1,2,3)).sqrt()
    return dict(delta_period=score(delta), control_period=score(control), control_delta=score(alt),
                rms=rms(delta), control_rms=rms(alt), hf=hf_fraction(delta),
                control_hf=hf_fraction(alt), control_energy=energy(control))


@torch.inference_mode()
def extract(net, imgs, params, pace):
    require(imgs.dtype == np.float32 and imgs.min() >= 0 and imgs.max() <= 1, "chip range")
    blocks = []
    for s in sections(len(imgs), pace):
        x = tensor(imgs[s])
        h, z = forward(net, x)
        blocks.append(to_numpy(dict(h=h, z=z, energy=energy(x), hf_fraction=hf_fraction(x),
                                    p2=phase(x, S["primary"]), p4=phase(x, S["secondary"]))))
    out = single_scores(arrays(blocks), params)
    require(all(np.isfinite(x).all() for x in out.values()), "scores")
    return out


def metadata(role):
    return dict(source=identity("fit.py", "capture047.py"), role=role,
                params=data.digest(OUT/"params.npz"), weight=P["weight_sha256"])


def scores(role):
    return data.read_pack(OUT/"scores"/(role+".npz"), metadata(role))


def run():
    pace = data.Pace()
    net = classifier()
    fit_info = data.read(OUT/"params.json")
    require(fit_info["gate"]["passed"], "development failed")
    params = data.read_pack(OUT/"params.npz", dict(source=identity("fit.py"), weight=P["weight_sha256"]))
    normal = data.clean("normal")
    require(np.array_equal(q8(normal), normal), "normal uint8")
    require([int(data.subset(MODEL,t)["success"].sum()) for t in TAGS] == P["expected_success"], "positives")
    template = tensor(params["template_p2"])
    center = (params["center_p2"] * params["template_p2"]).sum()
    for role in ("normal", *TAGS, "external", *ORDINARY, "cal17", *("q8_"+t for t in TAGS)):
        path = OUT/"scores"/(role+".npz")
        if path.is_file() and path.with_suffix(".json").is_file():
            m = data.read(path.with_suffix(".json"))
            if all(m.get(k) == v for k, v in metadata(role).items()) and m["sha256"] == data.digest(path):
                print("verified", role, flush=True)
                continue
        start = time.perf_counter()
        base = role.removeprefix("q8_")
        if role == "cal17":
            imgs = data.clean(role)
            ctx = dict(label=data.labels(role), scene=np.array([r["parent_scene"] for r in data.records()[role]]))
        elif role == "external":
            imgs = data.external()
            ctx = dict(data.subset(MODEL, role), serial=np.array([r["serial"] for r in data.external_records()]))
        elif role in TAGS or base in TAGS:
            imgs = data.cached(MODEL, base, normal)
            if base != role:
                imgs = q8(imgs)
            ctx = data.subset(MODEL, base)
        else:
            imgs = normal if role == "normal" else ordinary(normal, role)
            ctx = data.subset(MODEL, "normal")
        out = extract(net, imgs, params, pace)
        if role in ("normal","external",*TAGS):
            require(np.array_equal(out["pred"], ctx["pred"]),
                    (role, "replay mismatches", (out["pred"]!=ctx["pred"]).sum()))
        out.update({k:a for k,a in ctx.items() if k != "pred"})
        if role in TAGS:
            rng = torch.Generator(device=DEV).manual_seed(P["seed"]+TAGS.index(role))
            aux = arrays([to_numpy(paired(tensor(imgs[s]), tensor(normal[ctx["ids"][s]]), template, rng))
                          for s in sections(len(imgs), pace)])
            aux["control_period"] -= center
            out.update(aux)
        elapsed = time.perf_counter() - start
        data.store_pack(path, out, dict(metadata(role), seconds=elapsed, n=len(imgs), max_gpu_C=pace.maximum))
        print(role, len(imgs), round(elapsed, 2), "s", "peak", pace.maximum, "C", flush=True)
        del imgs
    from common import SUP
    cfg, binding = data.inventory(MODEL)
    parts = {k:dict(n=len(r), scenes=len({i["parent_scene"] for i in r}), files=[i["output"] for i in r])
             for k,r in data.records().items()}
    data.write(OUT/"inputs.json", dict(model=MODEL, dataset=data.manifest()["dataset_version"],
               manifest=data.P["manifest"], config=data.P["source"], folds=data.P["fold_seed"],
               context=data.P["context"][MODEL], external=data.P["external_hash"], parts=parts,
               checkpoint=str((ROOT/cfg["checkpoint"]).relative_to(ROOT)), sha256=P["weight_sha256"],
               caches=binding["cache_sha256"], supplement=data.digest(SUP), success=P["expected_success"],
               source=identity("fit.py","capture047.py"), torch=str(torch.__version__), numpy=np.__version__,
               python=sys.version, gpu=torch.cuda.get_device_name(), peak_MiB=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
