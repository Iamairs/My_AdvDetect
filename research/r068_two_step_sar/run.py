"""Adapt the two-stage SAR detector to the project MSTAR ResNet18."""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch
import torchattacks
import yaml
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import save_json, seed_everything, sha256_file
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frequency_score(images):
    # The source equation uses all bins. Log amplitude forms a real spectrogram.
    spectrum = torch.log1p(torch.fft.fft2(images * 255).abs()).flatten(1)
    cv = spectrum.std(dim=1, correction=0) / spectrum.mean(dim=1).clamp_min(1e-12)
    return -cv


def build_attack(primary, name, settings):
    if name == "fgsm":
        return torchattacks.FGSM(primary, eps=settings["epsilon"])
    return torchattacks.PGD(
        primary, eps=settings["epsilon"], alpha=settings["step_size"],
        steps=settings["steps"], random_start=False,
    )


def make_pairs(primary, name, images, labels, config):
    attack = build_attack(primary, name, config["attack"])
    parts = []
    for batch, target in zip(images.split(config["batch_size"]), labels.split(config["batch_size"]), strict=True):
        parts.append(attack(batch.cuda(), target.cuda()).detach().cpu())
    result = torch.cat(parts)
    if not torch.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("Attack output is outside the input range")
    if (result - images).abs().max() > config["attack"]["epsilon"] + 1e-6:
        raise ValueError("Attack output exceeds configured budget")
    return result


@torch.inference_mode()
def predict(model, images, batch_size):
    return torch.cat([model(batch.cuda()).argmax(dim=1).cpu() for batch in images.split(batch_size)])


def fine_tune(primary, train_x, train_y, val_x, val_y, config, output):
    train_adv = make_pairs(primary, "pgd", train_x, train_y, config)
    val_adv = make_pairs(primary, "pgd", val_x, val_y, config)
    batch_size = config["batch_size"]
    clean_floor = float((predict(primary, val_x, batch_size) == val_y).float().mean())
    clean_floor -= config["minimum_clean_accuracy_drop"]
    model = copy.deepcopy(primary).requires_grad_(True)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=config["momentum"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    fraction = config["adversarial_fraction"]
    best_accuracy, best_epoch = -1.0, None
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for indices in torch.randperm(len(train_y)).split(batch_size):
            target = train_y[indices].cuda()
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.cat((train_x[indices], train_adv[indices])).cuda())
            clean_logits, attack_logits = logits.chunk(2)
            loss = (1 - fraction) * F.cross_entropy(clean_logits, target)
            loss = loss + fraction * F.cross_entropy(attack_logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite adversarial fine-tuning loss")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * len(indices)
        scheduler.step()
        model.eval()
        clean_acc = float((predict(model, val_x, batch_size) == val_y).float().mean())
        attack_acc = float((predict(model, val_adv, batch_size) == val_y).float().mean())
        row = dict(epoch=epoch, train_loss=running_loss / len(train_y),
                   development_clean_accuracy=clean_acc, development_pgd_accuracy=attack_acc)
        print(json.dumps(row), flush=True)
        history.append(row)
        save_json(output / "training_history.json", history)
        if clean_acc >= clean_floor and attack_acc > best_accuracy:
            best_accuracy, best_epoch = attack_acc, epoch
            torch.save(model.state_dict(), output / "adversarial_resnet18.part")
            (output / "adversarial_resnet18.part").replace(output / "adversarial_resnet18.pt")
    if best_epoch is None:
        raise RuntimeError(f"No epoch met the development clean accuracy floor {clean_floor:.4f}")
    model.load_state_dict(torch.load(output / "adversarial_resnet18.pt", weights_only=True))
    return model.eval().requires_grad_(False), best_epoch


@torch.inference_mode()
def measure(primary, robust, batches):
    scores, ordinary, defended = [], [], []
    for batch in batches:
        images = torch.as_tensor(batch).cuda()
        scores.append(frequency_score(images).cpu().numpy())
        ordinary.append(primary(images).argmax(dim=1).cpu().numpy())
        defended.append(robust(images).argmax(dim=1).cpu().numpy())
    return dict(score=np.concatenate(scores), primary=np.concatenate(ordinary), robust=np.concatenate(defended))


def batches_from_array(images, batch_size):
    for i in range(0, len(images), batch_size):
        yield np.array(images[i:i + batch_size], copy=True)


def archives(config, dataset, inputs, checkpoint_sha, labels, image_shape):
    journal = read_json(ROOT / config["archive_index"])
    if journal["status"] != "complete":
        raise ValueError("Archive index is incomplete")
    data_sha = sha256_file(dataset / "conversion_manifest.json")
    for name in ("fgsm", "pgd", "autoattack"):
        archive = Path(journal["archives"][f"linear/resnet18/{name}"])
        binding = read_json(archive / "inputs.json")
        if (binding["split"] != "test" or binding["samples"] != inputs
                or binding["conversion_manifest_sha256"] != data_sha
                or read_json(archive / "metadata.json")["status"] != "complete"):
            raise ValueError(f"Archive dataset mismatch: {archive}")
        rows = read_json(archive / "summary.json")
        if {row["epsilon_pixels"] for row in rows} != {4, 8} or len(rows) != 2:
            raise ValueError(f"Unexpected attack budgets in {archive}")
        for row in rows:
            if row["checkpoint_sha256"] != checkpoint_sha or row["attack"]["name"] != name:
                raise ValueError(f"Archive classifier or attack mismatch: {archive}")
            tag = f'{name}_{row["epsilon_pixels"]}_255'
            folder = archive / "resnet18" / tag
            stats_path, data_path = folder / "scores.npz", folder / "adv_images.npy"
            if sha256_file(stats_path) != row["scores_sha256"] or sha256_file(data_path) != row["adv_sha256"]:
                raise ValueError(f"Archive checksum mismatch: {folder}")
            with np.load(stats_path, allow_pickle=False) as stats:
                np.testing.assert_array_equal(stats["sample_ids"], np.arange(len(labels)))
                np.testing.assert_array_equal(stats["labels"], labels)
                archived = (stats["clean_predictions"], stats["adv_predictions"])
            images = np.load(data_path, mmap_mode="r", allow_pickle=False)
            if images.shape != image_shape or images.dtype != np.float32:
                raise ValueError(f"Archive image shape or type mismatch: {folder}")
            yield tag, images, str(folder), archived


def decisions(entry, threshold):
    frequency = entry["score"] > threshold
    disagreement = entry["primary"] != entry["robust"]
    return frequency, disagreement, frequency | disagreement


def metrics(clean, adv, y, threshold):
    ok = clean["primary"] == y
    success = ok & (adv["primary"] != y)
    ordinary = decisions(clean, threshold)
    attacked = decisions(adv, threshold)
    row = dict(n=len(y), n_clean_correct=int(ok.sum()), n_success=int(success.sum()),
               primary_clean_accuracy=float(ok.mean()),
               robust_clean_accuracy=float((clean["robust"] == y).mean()),
               primary_attacked_accuracy=float((adv["primary"] == y).mean()),
               robust_attacked_accuracy=float((adv["robust"] == y).mean()))
    for group, clean_reject, attack_reject in zip(("frequency", "disagreement", "cascade"), ordinary, attacked, strict=True):
        row[group + "_fpr"] = float(clean_reject.mean())
        row[group + "_tpr_all"] = float(attack_reject.mean())
        row[group + "_tpr_success"] = float(attack_reject[success].mean()) if success.any() else None
        row[group + "_balanced_accuracy"] = float((1 - clean_reject.mean() + attack_reject.mean()) / 2)
    row["frequency_auroc_all"] = float(roc_auc_score(
        np.r_[np.zeros(len(y)), np.ones(len(y))], np.r_[clean["score"], adv["score"]],
    ))
    row["stage1_n_success"] = int((attacked[0] & success).sum())
    row["stage2_new_n_success"] = int((~attacked[0] & attacked[1] & success).sum())
    row["passed_n_success"] = int((~attacked[2] & success).sum())
    return row


def main():
    config_path = Path(__file__).with_name("protocol.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    torch.set_num_threads(4)
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "resolved_config.json", config)
    checkpoint, dataset = ROOT / config["checkpoint"], ROOT / config["dataset"]
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    validate_classifier_dataset(payload, dataset)
    checkpoint_sha = sha256_file(checkpoint)
    primary = MstarResNet18(payload).cuda().eval().requires_grad_(False)
    data_config = {"dataset_root": str(dataset)}
    _, classes, train_x, train_y, train_records = read_data({**data_config, "split": "train"})
    _, _, val_x, val_y, val_records = read_data({**data_config, "split": "val"})
    _, _, test_x, test_y, test_records = read_data({**data_config, "split": "test"})
    if classes != primary.classes:
        raise ValueError("Class labels mismatch")
    sample_hashes = [{row["png_sha256"] for row in records}
                     for records in (train_records, val_records, test_records)]
    if len(set.union(*sample_hashes)) != sum(map(len, sample_hashes)):
        raise ValueError("Train, validation and test share image content")
    roles = read_json(ROOT / config["validation_split"])
    val_ids = {row["path"].removeprefix("val/"): i for i, row in enumerate(val_records)}
    development = [val_ids[name] for name in roles["selection"]]
    calibration = [val_ids[name] for name in roles["calibration"]]
    if set(development) & set(calibration) or len(set(development + calibration)) != len(val_x):
        raise ValueError("Development/calibration partition is not disjoint and complete")
    print(f"fit={len(train_x)} development={len(development)} calibration={len(calibration)} test={len(test_x)}", flush=True)
    robust, epoch = fine_tune(primary, train_x, train_y, val_x[development], val_y[development], config, output)
    batch_size = config["batch_size"]
    cal = measure(primary, robust, val_x[calibration].split(batch_size))
    threshold = calibrate_threshold(cal["score"], config["target_fpr"])
    # Use the next observed abnormal score above the strict calibration bound as
    # the paper's inclusive threshold on -CV. This is equivalent on float32 values.
    cutoff = threshold["threshold"]
    inclusive_cv = float(-np.nextafter(np.float32(cutoff), np.float32(np.inf)))
    cal_rates = [float(mask.mean()) for mask in decisions(cal, cutoff)]
    save_json(output / "evaluation_binding.json", dict(
        classifier_sha256=checkpoint_sha, robust_sha256=sha256_file(output / "adversarial_resnet18.pt"),
        manifest_sha256=sha256_file(dataset / "conversion_manifest.json"), best_epoch=epoch,
        development_ids=development, calibration_ids=calibration, threshold_cv_inclusive=inclusive_cv,
        calibration_frequency_fpr=cal_rates[0], calibration_disagreement_fpr=cal_rates[1],
        calibration_cascade_fpr=cal_rates[2], torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
    ))
    clean = measure(primary, robust, test_x.split(batch_size))
    saved = {f"clean_{key}": values for key, values in clean.items()}
    results = []

    def evaluate(tag, batches, source, cached=None):
        adv = measure(primary, robust, batches)
        if cached is not None:
            clean_diff = int((cached[0] != clean["primary"]).sum())
            adv_diff = int((cached[1] != adv["primary"]).sum())
            if clean_diff or adv_diff:
                print(f"{tag} cache replay differences: clean={clean_diff} adv={adv_diff}", flush=True)
        else:
            clean_diff, adv_diff = 0, 0
        stats = metrics(clean, adv, test_y.numpy(), cutoff)
        results.append(dict(condition=tag, source=source, replay_clean_diff=clean_diff,
                            replay_adv_diff=adv_diff, **stats))
        saved.update({f"{tag}_{key}": values for key, values in adv.items()})
        print(tag, json.dumps(stats), flush=True)

    for name in ("fgsm", "pgd"):
        test_adv = make_pairs(primary, name, test_x, test_y, config)
        evaluate(f"{name}_paper_budget", test_adv.split(batch_size), "generated with paper budget")
    for tag, images, source, cached in archives(config, dataset, test_records, checkpoint_sha, test_y.numpy(), tuple(test_x.shape)):
        evaluate(tag, batches_from_array(images, batch_size), source, cached)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    np.savez_compressed(output / "scores.npz", labels=test_y.numpy(), **saved)
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
