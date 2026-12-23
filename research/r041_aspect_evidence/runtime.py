"""Frozen single-center detectors, score replay, and device-resident latency measurements."""

import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml
from threadpoolctl import threadpool_limits
from common import ROOT, OUT, CFG, PLAN, P, MODELS, verified, layout, sha, read_json, require, split
from decision import fold_array
from prepare import read_images, supplement
from geometry import locals_for_grid
from translation_detector import TranslationDetector
from orbit import OPTIONS

RULE = OPTIONS["runtime"]
HEADS = OUT / "heads"


class TableLookup(nn.Module):
    """Vectorized implementation of the frozen three-layer angle score for timing only."""

    def __init__(self, model, taps, bank, scene, cut):
        super().__init__()
        self.model = model
        self.taps = taps
        self.prefix = int(getattr(model.backbone, "num_prefix_tokens", 0))
        table, _ = locals_for_grid(bank, scene)
        self.register_buffer("cut", torch.tensor(cut, dtype=torch.float64))
        for j in range(len(taps)):
            for param in ["mean", "proj"]:
                self.register_buffer(
                    f"{param}{j}", torch.as_tensor(bank[f"{param}{j}"], dtype=torch.float64)
                )
            for label, part in zip(
                ["center", "axis", "discount"],
                zip(*(table[i][j] for i in range(len(table))), strict=True),
            ):
                self.register_buffer(
                    f"{label}{j}", torch.as_tensor(np.stack(part), dtype=torch.float64)
                )

    def forward(self, x, az):
        values = []

        def pool(module, args, out):
            values.append(
                out[:, self.prefix :].mean(1) if out.ndim == 3 else out.flatten(2).mean(2)
            )

        hs = [self.model.backbone.get_submodule(k).register_forward_hook(pool) for k in self.taps]
        try:
            logits = self.model(x)
        finally:
            for h in hs:
                h.remove()
        order = torch.argsort(logits, descending=True, stable=True)[:, :2]
        bins = 360 // CFG["grid"]
        ind = order * bins + (torch.round(az / CFG["grid"]).long() % bins)[:, None]
        total = 0.0
        for j, v in enumerate(values):
            get = lambda k: getattr(self, f"{k}{j}")
            cur = (v.double() - get("mean")) @ get("proj")
            delta = cur[:, None, :] - get("center")[ind]
            comp = (get("axis")[ind] @ delta.unsqueeze(-1)).squeeze(-1)
            energy = delta.square().sum(2) - (comp.square() * get("discount")[ind]).sum(2)
            total += energy.clamp_min(0) / delta.shape[2]
        score = (total / len(values)).amin(1)
        return {"score": score, "alarm": score > self.cut, "logits": logits}


def load_models(name, device):
    m = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    spec = m["models"][name]
    cfg = read_json(ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json")
    binding = read_json(ROOT / m["output_dir"] / f"{name}_binding.json")
    ck = ROOT / cfg["checkpoint"]
    files = [x for x in read_json(HEADS / "manifest.json") if x["model"] == name]
    require(len(files) == 3 and sha(ck) == PLAN["models"][name]["checkpoint"], "weights")
    for i, r in enumerate(files):
        require(
            r["file"] == f"{name}_fold{i+1}.npz" and sha(HEADS / r["file"]) == r["sha256"],
            r["file"],
        )
    det = TranslationDetector.load(ck, HEADS / files[0]["file"], device)
    src, bank, ev, keep, old = verified(name)
    refcuts = pd.read_csv(OUT / f"{name}_thresholds.csv", usecols=["original"]).original.to_numpy()
    fold = fold_array(len(ev["label"]), split(ev["scene"]))
    ref = (
        TableLookup(det.model, spec["taps"], bank, src["train_scene"][keep], refcuts[fold == 0][0])
        .eval()
        .to(device)
    )
    return cfg, binding, ev, det, ref, files, fold, refcuts


def conditions(name, normal, cfg, binding, ev):
    for role in P["roles"]:
        if role == "normal":
            yield role, normal
        elif role in P["supplementary"]:
            yield role, supplement(name, role, ev, normal)
        else:
            path = next(
                f
                for p in cfg["archives"]
                if (f := ROOT / p / name / role / "adv_images.npy").exists()
            )
            require(sha(path) == binding["cache_sha256"][role], role)
            yield role, np.load(path, mmap_mode="r")


def sizes(module):
    return sum(
        t.numel() * t.element_size()
        for k, t in module.named_buffers()
        if not k.startswith("model.")
    )


@torch.inference_mode()
def replay(name, device, normal, models):
    cfg, binding, ev, det, ref, files, fold, refcuts = models
    ids, roles = layout(ev)
    with np.load(OUT / f"{name}_self.npz") as a:
        desired = {
            k: a[k] for k in ("original", "original_flag", "self_consensus", "self_consensus_flag")
        }
    with np.load(OUT / f"{name}_info.npz") as a:
        expected = a["order"][:, 0]
    batch = P["batch"]
    require(RULE["verify"] % batch == 0, "check intervals")
    result = []
    for role, x in conditions(name, normal, cfg, binding, ev):
        starts = (
            batch * np.linspace(0, len(x) // batch - 1, RULE["verify"] // batch, dtype=int)
        ).tolist()
        items = []
        for j in starts:
            ii = np.arange(roles[role].start + j, roles[role].start + j + batch)
            i = ids[ii]
            t = torch.as_tensor(x[j : j + batch].copy(), device=device)
            az = torch.as_tensor(ev["az"][i], device=device, dtype=torch.float64)
            old = ref(t, az)
            vals = {}
            for method, packed in [("sequential", False), ("packed", True)]:
                obj = det.predict(t, packed=packed)
                mag = torch.stack([obj["deep"], obj["decision"]], axis=1).cpu().numpy()
                units = np.array([r["scale"] for r in files])[fold[i]]
                cut = np.array([r["threshold"] for r in files])[fold[i]]
                peak = (mag / units).max(1)
                q = peak / (1 + peak) + obj["conflict"].cpu().numpy()
                flag = q > cut
                m = fold[i] == 0
                require(np.allclose(q[m], obj["score"].cpu().numpy()[m]), "direct scores")
                require(np.array_equal(flag[m], obj["alarm"].cpu().numpy()[m]), "direct alarms")
                vals[method] = (q, flag, obj["logits"].argmax(1).cpu().numpy())
            base = old["score"].cpu().numpy()
            vals["table"] = (base, base > refcuts[i], old["logits"].argmax(1).cpu().numpy())
            for tag, (q, flag, pred) in vals.items():
                target = "original" if tag == "table" else "self_consensus"
                e = abs(q - desired[target][ii])
                shifted = pred != expected[ii]
                changed = flag != desired[target + "_flag"][ii]
                items.append(
                    dict(
                        model=name,
                        condition=role,
                        method=tag,
                        n=len(i),
                        max_error=e.max(),
                        sum_error=e.sum(),
                        changed=changed.sum(),
                        class_change=shifted.sum(),
                        changed_same_class=(changed & ~shifted).sum(),
                    )
                )
        rows = pd.DataFrame(items)
        for method, group in rows.groupby("method"):
            r = group.sum(numeric_only=True).to_dict()
            r["max_error"] = group.max_error.max()
            r["mean_error"] = r.pop("sum_error") / r["n"]
            result.append(dict(model=name, condition=role, method=method, **r))
        print(name, role, "checked", flush=True)
    q = pd.DataFrame(result)
    q.to_csv(OUT / f"{name}_direct_replay.csv", index=False)
    print(
        q.groupby("method")[["n", "changed", "class_change", "changed_same_class"]]
        .sum()
        .to_string()
    )
    for method in ["table", "sequential"]:
        idx = q.method == method
        require(q.loc[idx, "max_error"].max() < 1e-4 and q.loc[idx, "changed"].sum() == 0, method)


@torch.inference_mode()
def timing(name, device, normal, models):
    _, _, ev, det, ref, files, _, _ = models
    rows = []
    require(device == "cuda", "GPU timing")
    for batch in RULE["batches"]:
        x = torch.as_tensor(normal[:batch], device=device)
        az = torch.as_tensor(ev["az"][:batch], device=device, dtype=torch.float64)
        calls = {
            "classifier": lambda: det.model(x),
            "table": lambda: ref(x, az),
            "sequential": lambda: det(x, False),
            "packed": lambda: det(x, True),
        }
        sync = torch.cuda.synchronize
        for call in calls.values():
            for _ in range(RULE["warmups"]):
                call()
        sync()
        for rep in range(RULE["repeats"]):
            for label in np.roll(list(calls), rep):
                sync()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start = time.perf_counter()
                obj = calls[label]()
                sync()
                dt = (time.perf_counter() - start) * 1000
                peak = torch.cuda.max_memory_allocated() - before
                del obj
                rows.append(
                    dict(
                        model=name,
                        device=torch.cuda.get_device_name(),
                        batch=batch,
                        repeat=rep,
                        method=label,
                        ms=dt,
                        per_image=dt / batch,
                        peak_extra_mib=peak / 2**20,
                        buffer_bytes=(
                            0 if label == "classifier" else sizes(ref if label == "table" else det)
                        ),
                        file_bytes=(
                            files[0]["bytes"] if label in ("sequential", "packed") else np.nan
                        ),
                    )
                )
    q = pd.DataFrame(rows)
    q.to_csv(OUT / f"{name}_timing.csv", index=False)
    print(
        name, q.groupby(["batch", "method"])["per_image"].median().round(3).to_string(), flush=True
    )


def collect(tag):
    files = [OUT / f"{name}_{tag}.csv" for name in MODELS]
    if all(f.exists() for f in files):
        q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        q.to_csv(OUT / f"{tag}.csv", index=False)
        if tag == "timing":
            stats = q.groupby(["model", "batch", "method"]).agg(
                p50=("per_image", "median"),
                p95=("per_image", lambda v: np.quantile(v, 0.95)),
                peak_extra_mib=("peak_extra_mib", "max"),
                buffer_bytes=("buffer_bytes", "first"),
                file_bytes=("file_bytes", "first"),
            )
            stats.to_csv(OUT / "timing_summary.csv")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(1, user_api="blas"):
        normal = read_images()[-1]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for name in [a for a in sys.argv[1:] if not a.startswith("--")] or MODELS:
            bundle = load_models(name, device)
            if "--time-only" not in sys.argv:
                replay(name, device, normal, bundle)
            if "--check-only" not in sys.argv:
                timing(name, device, normal, bundle)
            del bundle
            torch.cuda.empty_cache()
        collect("direct_replay")
        collect("timing")
