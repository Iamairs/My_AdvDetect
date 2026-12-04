"""Generate paired float32 samples for the MSTAR classifier robustness study."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import torch
import torchattacks

from advdetect.attacks import build_attack
from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset, validate_mstar_dataset
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path


def read_data(config):
    root = resolve_path(config['dataset_root'])
    manifest = validate_mstar_dataset(root)
    split = config['split']
    dataset = MstarImages(root / split)
    records = {row['output']: row for row in manifest['records']}
    limit = int(config.get('limit', len(dataset)))
    if not 1 <= limit <= len(dataset):
        raise ValueError('limit must be positive and within the split size')
    images, labels, inputs = [], [], []
    for index, (filename, expected_label) in enumerate(dataset.dataset.samples[:limit]):
        path = Path(filename)
        relative = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        if digest != records[relative]['png_sha256']:
            raise ValueError(f'PNG differs from the conversion manifest: {relative}')
        image, label, sample_id = dataset[index]
        if sample_id != index or label != expected_label or image.shape != (1, 128, 128):
            raise ValueError(f'Unexpected image shape or identity: {relative}')
        images.append(image)
        labels.append(label)
        inputs.append({'id': index, 'label': label, 'path': relative, 'png_sha256': digest})
    return root, dataset.classes, torch.stack(images), torch.tensor(labels), inputs


@torch.no_grad()
def evaluate(model, images, batch_size):
    return torch.cat([model(batch).argmax(1) for batch in images.split(batch_size)])


def write_progress(path, completed_batches):
    temporary = path.with_suffix('.tmp')
    save_json(temporary, {'completed_batches': completed_batches})
    temporary.replace(path)


def write_group(directory, model, images, labels, clean, binding, batch_size, seed):
    attack_config = binding['attack']
    epsilon = attack_config.get('epsilon')
    final = directory / 'adv_images.npy'
    manifest = directory / 'manifest.json'
    scores = directory / 'scores.npz'
    if manifest.is_file():
        result = json.loads(manifest.read_text(encoding='utf-8'))
        if (any(result[key] != value for key, value in binding.items())
                or sha256_file(final) != result['adv_sha256'] or sha256_file(scores) != result['scores_sha256']):
            raise ValueError(f'Completed attack output failed verification: {directory}')
        return result

    attack = build_attack(model, attack_config)
    partial = directory / 'adv_images.partial.npy'
    status = directory / 'progress.json'
    if status.is_file():
        progress = json.loads(status.read_text(encoding='utf-8'))
        completed_batches = int(progress['completed_batches'])
        stream = np.load(final if final.is_file() else partial, mmap_mode='r+')
        if stream.shape != tuple(images.shape) or stream.dtype != np.float32:
            raise ValueError(f'Partial attack output has an invalid shape or dtype: {directory}')
    else:
        stream = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=tuple(images.shape))
        completed_batches = 0
        write_progress(status, 0)
    predictions, linf_distances, l2_distances = [], [], []
    for batch_index, start in enumerate(range(0, len(images), batch_size)):
        stop = min(len(images), start + batch_size)
        original = images[start:stop]
        cached = batch_index < completed_batches
        if cached:
            adversarial = torch.as_tensor(np.array(stream[start:stop]), device=images.device)
        else:
            seed_everything(seed + batch_index)
            with torch.enable_grad():
                adversarial = attack(original, labels[start:stop]).detach()
        if adversarial.shape != original.shape or adversarial.dtype != original.dtype:
            raise ValueError('Unexpected adversarial batch shape or dtype')
        if not torch.isfinite(adversarial).all() or adversarial.min() < 0 or adversarial.max() > 1:
            raise ValueError('Adversarial pixels must be finite and in [0, 1]')
        difference = (adversarial - original).flatten(1)
        linf = difference.abs().amax(1)
        if epsilon is not None and linf.max() > epsilon + 1e-6:
            raise ValueError(f'Adversarial batch exceeds the Linf budget at sample {start}')
        predictions.append(evaluate(model, adversarial, batch_size).cpu().numpy())
        linf_distances.append(linf.cpu().numpy())
        l2_distances.append(difference.norm(dim=1).cpu().numpy())
        if not cached:
            stream[start:stop] = adversarial.cpu().numpy()
            stream.flush()
            write_progress(status, batch_index + 1)
            print(f'{directory.parent.name}/{directory.name} {stop}/{len(images)}', flush=True)
    del stream
    if partial.is_file():
        partial.replace(final)
    predicted, linf, l2 = map(np.concatenate, (predictions, linf_distances, l2_distances))
    label_array, clean_array = labels.cpu().numpy(), clean.cpu().numpy()
    correct = clean_array == label_array
    success = correct & (predicted != label_array)
    np.savez_compressed(scores, sample_ids=np.arange(len(images)), labels=label_array,
                        clean_predictions=clean_array, adv_predictions=predicted, linf=linf, l2=l2,
                        attack_success=success)
    result = {**binding, 'shape': list(images.shape), 'dtype': 'float32', 'clean_correct': int(correct.sum()),
              'adv_correct': int((predicted == label_array).sum()), 'successful_attacks': int(success.sum()),
              'max_linf': float(linf.max()), 'max_l2': float(l2.max()),
              'adv_sha256': sha256_file(final), 'scores_sha256': sha256_file(scores)}
    temporary = manifest.with_suffix('.tmp')
    save_json(temporary, result)
    temporary.replace(manifest)
    status.unlink(missing_ok=True)
    return result


def attack_variants(config, num_classes):
    attacks = config.get('attacks')
    if attacks is None:
        attacks = [load_config(path)['attack'] for path in config['attack_configs']]
    for attack in attacks:
        name = attack['name']
        if attack.get('norm', 'Linf') == 'L2':
            yield name, None, attack
            continue
        for pixels in config['epsilon_pixels']:
            epsilon = int(pixels) / 255
            settings = {**attack, 'epsilon': epsilon}
            if name in {'pgd', 'bim'}:
                settings['step_size'] *= epsilon / attack['epsilon']
            elif name == 'autoattack':
                settings.update(n_classes=num_classes, verbose=False)
            yield f'{name}_{pixels}_255', pixels, settings


def run(config, output):
    torch.set_num_threads(int(config['cpu_threads']))
    device = choose_device(config['device'])
    batch_size = int(config['batch_size'])
    root, classes, images, labels, inputs = read_data(config)
    images, labels = images.to(device), labels.to(device)
    manifest_sha = sha256_file(root / 'conversion_manifest.json')
    variants = list(attack_variants(config, len(classes)))
    if len({token for token, _, _ in variants}) != len(variants):
        raise ValueError('Attack variants must have unique directory names')
    checkpoints = {name: resolve_path(path) for name, path in config['checkpoints'].items()}
    weight_hashes = {name: sha256_file(path) for name, path in checkpoints.items()}
    run_binding = {'dataset_root': str(root), 'split': config['split'], 'conversion_manifest_sha256': manifest_sha,
                   'class_names': classes, 'samples': inputs, 'checkpoint_sha256': weight_hashes,
                   'attacks': [attack for _, _, attack in variants], 'script_sha256': sha256_file(Path(__file__)),
                   'factory_sha256': sha256_file(ROOT / 'src/advdetect/attacks/standard/library.py'),
                   'torchattacks_version': torchattacks.__version__, 'torch_version': str(torch.__version__),
                   'device': str(device)}
    input_path = output / 'inputs.json'
    if input_path.is_file() and json.loads(input_path.read_text(encoding='utf-8')) != run_binding:
        raise ValueError('Existing run was created with different inputs or implementation')
    save_json(input_path, run_binding)
    results = []
    for name, checkpoint in checkpoints.items():
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        validate_classifier_dataset(payload, root)
        model = MstarClassifier(payload).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        if model.classes != classes or payload['image_size'] != images.shape[-1]:
            raise ValueError(f'Checkpoint classes or image size differ: {checkpoint}')
        model_binding = {'model': name, 'architecture': model.architecture, 'checkpoint': str(checkpoint),
                         'checkpoint_sha256': weight_hashes[name]}
        clean = evaluate(model, images, batch_size)
        print(f'{name}: clean correct {int(clean.eq(labels).sum())}/{len(labels)}', flush=True)
        for token, pixels, attack in variants:
            group = output / name / token
            group.mkdir(parents=True, exist_ok=True)
            binding = {**model_binding, 'attack': attack, 'epsilon_pixels': pixels, 'directory': str(group)}
            result = write_group(group, model, images, labels, clean, binding, batch_size, int(config['seed']))
            results.append(result)
            save_json(output / 'summary.json', results)
            print(f"{name}/{group.name}: {result['successful_attacks']}/{result['clean_correct']} successful", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/sar_benchmark/mstar_v3_standard_attacks.yaml')
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if args.resume:
        output = resolve_path(args.resume)
        if load_config(output / 'config.yaml') != config:
            raise ValueError('Resume requires the original experiment configuration')
    else:
        output = create_run(config, 'mstar-standard-attacks')
    print(f'RUN_DIR={output}', flush=True)
    try:
        run(config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', script_sha256=sha256_file(Path(__file__)),
               torchattacks_version=torchattacks.__version__)


if __name__ == '__main__':
    main()
