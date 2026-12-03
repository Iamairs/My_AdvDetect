"""Train the MSTAR score model and select an EMA checkpoint."""
from __future__ import annotations

import copy

import numpy as np
import torch

from advdetect.utils.artifacts import save_json, seed_everything, sha256_file
from advdetect.utils.config import resolve_path

from .data import load_split, scene_holdout
from .score import ScoreModel


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _denoising_loss(model, images, time_bounds, generator):
    lower, upper = time_bounds
    times = torch.rand(len(images), device=images.device, generator=generator) * (upper - lower) + lower
    noise = torch.randn(images.shape, device=images.device, generator=generator)
    return model.loss(images, times, noise)


@torch.no_grad()
def _validation_loss(model, images, batch_size, device, seed, time_bounds):
    generator = torch.Generator(device=device).manual_seed(seed)
    total = sum(float(_denoising_loss(model, batch.to(device), time_bounds, generator)) * len(batch)
                for batch in images.split(batch_size))
    return total / len(images)


def train_score(config, directory, device):
    settings = config["score_training"]
    batch_size = int(settings["batch_size"])
    checkpoints = sorted(set(settings["selection_steps"]))
    if not checkpoints or min(checkpoints[0], batch_size, settings["checkpoint_every"]) < 1:
        raise ValueError("Score training needs positive checkpoint steps, frequency, and batch size")
    if not 0 < settings["time_epsilon"] < min(config["probe_candidates"]) / 1000:
        raise ValueError("Time epsilon must precede every EPS cutoff")
    seed = int(config["seed"])
    seed_everything(seed)
    root = resolve_path(config["dataset_root"])
    train = load_split(root, "train")
    fit_ids, selection_ids = scene_holdout(train.scenes, settings["selection_scene_fraction"], seed)
    fit, selection = train.images[fit_ids], train.images[selection_ids]
    groups = {"fit": fit_ids.tolist(), "selection": selection_ids.tolist()}
    save_json(directory / "score_split.json", groups)
    binding = {
        "score_config": config["score_model"], "training_config": settings, "seed": seed,
        "dataset_sha256": sha256_file(root / "conversion_manifest.json"), "split": groups,
        "device": str(device), "torch_version": str(torch.__version__),
    }

    model = ScoreModel(config["score_model"]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 betas=(settings["beta1"], 0.999), eps=settings["adam_epsilon"])
    batches = (len(fit) + batch_size - 1) // batch_size
    latest = directory / "score_latest.pt"
    best = directory / "score_best.pt"
    history, step = [], 0
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["binding"] != binding:
            raise ValueError("Score training checkpoint binding differs")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        history, step = state["history"], state["step"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)

    maximum = checkpoints[-1]
    time_bounds = (float(settings["time_epsilon"]), 1.0)
    generator = torch.Generator(device=device)
    model.train()
    while step < maximum:
        epoch, position = divmod(step, batches)
        shuffle = torch.Generator().manual_seed(seed + epoch)
        permutation = torch.randperm(len(fit), generator=shuffle)
        for ids in permutation.split(batch_size)[position:]:
            images = fit[ids].to(device)
            generator.manual_seed(seed + step)
            optimizer.zero_grad(set_to_none=True)
            loss = _denoising_loss(model, images, time_bounds, generator)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite score loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"], error_if_nonfinite=True)
            warmup = max(1, settings["warmup_steps"])
            optimizer.param_groups[0]["lr"] = settings["learning_rate"] * min(1, (step + 1) / warmup)
            optimizer.step()
            with torch.no_grad():
                for average, current in zip(ema.parameters(), model.parameters(), strict=True):
                    average.lerp_(current, 1 - settings["ema_decay"])
            step += 1
            select = step in checkpoints
            if select:
                full = _validation_loss(ema, selection, batch_size, device, seed + 1, time_bounds)
                low = _validation_loss(ema, selection, batch_size, device, seed + 2,
                                       (time_bounds[0], max(config["probe_candidates"]) / 1000))
                if not np.isfinite([full, low]).all():
                    raise FloatingPointError(f"Nonfinite score validation at step {step}")
                previous = min((row["loss"] for row in history), default=float("inf"))
                history.append({"step": step, "loss": full, "probe_range_loss": low})
                if full < previous:
                    save_checkpoint(best, {
                        "format": "eps_ad_mstar_score_v1", "binding": binding,
                        "state": ema.state_dict(), "step": step,
                    })
            if step % settings["checkpoint_every"] == 0 or select:
                save_checkpoint(latest, {
                    "binding": binding, "step": step, "history": history, "model": model.state_dict(),
                    "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                })
                print(f"score {step}/{maximum} loss={float(loss.detach()):.6f}", flush=True)
            if step == maximum:
                break
    save_json(directory / "score_history.json", history)
    if not best.is_file():
        raise FileNotFoundError(f"Selected score checkpoint is missing: {best}")
    return best


def load_score(config, checkpoint, device):
    root = resolve_path(config["dataset_root"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (payload.get("format") != "eps_ad_mstar_score_v1"
            or payload["binding"]["dataset_sha256"] != sha256_file(root / "conversion_manifest.json")
            or payload["binding"]["score_config"] != config["score_model"]):
        raise ValueError("Score checkpoint binding differs")
    model = ScoreModel(config["score_model"]).to(device)
    model.load_state_dict(payload["state"], strict=True)
    return model.eval().requires_grad_(False)
