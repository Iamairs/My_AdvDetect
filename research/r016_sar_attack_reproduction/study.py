from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch.nn import functional as F
import torchattacks

from advdetect.attacks.standard.sar import sraw, tps_grid
from advdetect.attacks.standard.scattering import ASCMRenderer, smgaa_one
from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.config import load_config, resolve_path, project_root
from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file, stable_hash, seed_everything


SOURCE_PATHS = ['src/advdetect/attacks/standard/scattering.py', 'src/advdetect/attacks/standard/sar.py',
                'src/advdetect/models/mstar.py', 'src/advdetect/datasets/mstar.py',
                'research/r016_sar_attack_reproduction/study.py',
                'third_party/smgaa/utils.py', 'third_party/smgaa/SMGAA.py',
                'third_party/sar_atr_transattack/attack/sraw.py',
                'third_party/sar_atr_transattack/mstar_attack.py']


def save_tensor(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def select_ids(dataset, config):
    partition = config['dataset'].get('partition')
    if partition:
        p = json.loads(resolve_path(partition).read_text(encoding='utf-8'))
        available = sorted(p['evaluation_ids'])
        if set(available) & set(p['calibration_ids']) or sorted(available+p['calibration_ids']) != list(range(len(dataset))):
            raise ValueError('Invalid frozen target calibration/evaluation IDs')
    else:
        available = list(range(len(dataset)))
    count = int(config['dataset']['limit'])
    if count <= 0 or count >= len(available):
        return available
    rng = np.random.default_rng(int(config['seed']))
    chosen = []
    for cls in range(len(dataset.classes)):
        pool = [i for i in available if dataset.targets[i] == cls]
        n = count//len(dataset.classes) + int(cls < count%len(dataset.classes))
        if n > len(pool):
            raise ValueError('Not enough examples for balanced evaluation')
        chosen.extend(rng.permutation(pool)[:n].tolist())
    return sorted(chosen)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def case_metrics(clean, adv, label, clean_logits, logits):
    mse = float((clean-adv).square().mean())
    correct = int(clean_logits.argmax()) == label
    wrong = int(logits.argmax()) != label
    return {'clean_correct': correct, 'attack_success': correct and wrong,
            'adversarial_correct': not wrong, 'clean_prediction': int(clean_logits.argmax()),
            'adversarial_prediction': int(logits.argmax()),
            'psnr_db': -10*np.log10(mse) if mse > 0 else None,
            'ssim': float(structural_similarity(clean.squeeze().numpy(), adv.squeeze().numpy(), data_range=1.)),
            'linf': float((clean-adv).abs().max()), 'l2': float((clean-adv).square().sum().sqrt())}


def summarize(rows):
    clean_correct = sum(r['clean_correct'] for r in rows)
    success = sum(r['attack_success'] for r in rows)
    n = len(rows)
    return {'samples': n, 'clean_correct': clean_correct, 'successful_attacks': success,
            'clean_accuracy': clean_correct/n, 'asr_clean_correct': success/clean_correct if clean_correct else None,
            'adversarial_accuracy_all': sum(r['adversarial_correct'] for r in rows)/n,
            'psnr_mean_finite_db': float(np.mean([r['psnr_db'] for r in rows if r['psnr_db'] is not None])),
            'unchanged_images': sum(r['psnr_db'] is None for r in rows),
            'ssim_mean': float(np.mean([r['ssim'] for r in rows])),
            'linf_mean': float(np.mean([r['linf'] for r in rows])),
            'generation_seconds_total': sum(r['generation_seconds'] for r in rows),
            'generation_seconds_per_image': float(np.mean([r['generation_seconds'] for r in rows])),
            'timing_scope': 'wall_time_with_GPU_sync; another_user_purification_job_may_share_GPU; not_isolated_latency'}


def generate(config, directory):
    torch.set_num_threads(int(config['cpu_threads']))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device(config['device'])
    root = resolve_path(config['dataset']['root'])
    dataset = MstarImages(root / config['dataset']['split'])
    checkpoint = resolve_path(config['model']['checkpoint'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    validate_classifier_dataset(payload, root)
    model = MstarResNet18(payload).to(device).eval().requires_grad_(False)
    ids = select_ids(dataset, config)
    source_hashes = {p: sha256_file(project_root()/p) for p in SOURCE_PATHS}
    binding = {'model_sha256': sha256_file(checkpoint), 'conversion_manifest_sha256': sha256_file(root/'conversion_manifest.json'),
               'config_sha256': stable_hash(config), 'source_hashes': source_hashes,
               'partition_sha256': sha256_file(resolve_path(config['dataset']['partition'])) if config['dataset'].get('partition') else None}
    digest = stable_hash(binding)
    entries, images, labels = [], [], []
    for identity in ids:
        image, label, _ = dataset[identity]
        path = Path(dataset.dataset.samples[identity][0])
        entries.append({'id': identity, 'path': path.relative_to(root).as_posix(), 'label': label, 'png_sha256': sha256_file(path)})
        images.append(image); labels.append(label)
    clean, labels = torch.stack(images), torch.tensor(labels)
    logits = []
    with torch.no_grad():
        for start in range(0, len(ids), 16):
            logits.append(model(clean[start:start+16].to(device)).cpu())
    logits = torch.cat(logits)
    binding.update({'binding_sha256': digest, 'entries': entries, 'classes': dataset.classes,
                    'selection': 'balanced_by_ground_truth_before_model_predictions',
                    'scope': config['scope'], 'partition_sha256': sha256_file(resolve_path(config['dataset']['partition']))
                    if config['dataset'].get('partition') else None})
    binding_path = directory/'binding.json'
    if binding_path.exists() and json.loads(binding_path.read_text(encoding='utf-8')) != binding:
        raise ValueError('Run binding changed; choose a new directory')
    save_json(binding_path, binding)
    snapshot = directory/'source_snapshot'
    for relative in SOURCE_PATHS:
        destination = snapshot/relative; destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and sha256_file(destination) != source_hashes[relative]:
            raise ValueError('Snapshot mismatch')
        destination.write_bytes((project_root()/relative).read_bytes())
    save_tensor(directory/'clean.pt', {'images': clean, 'labels': labels, 'ids': ids, 'logits': logits, 'binding_sha256': digest})
    renderer = ASCMRenderer().to(device)
    summary = {}
    for method in config['methods']:
        name, kind = method['name'], method['kind']
        rows, attacks, details = [], [], []
        for index, identity in enumerate(ids):
            cached = directory/'cases'/name/f'{identity:05d}.pt'
            image, label = clean[index:index+1].to(device), int(labels[index])
            seed = int(config['seed']) + identity + sum(map(ord, name))
            if cached.exists():
                result = torch.load(cached, map_location='cpu', weights_only=False)
                if result['binding_sha256'] != digest or result['method'] != method:
                    raise ValueError('Stale attack cache')
            else:
                seed_everything(seed); sync(device); started = time.perf_counter()
                if kind == 'resample_control':
                    with torch.no_grad():
                        maps = torch.zeros(3, 3, 2, device=device)
                        adv = F.grid_sample(image, tps_grid(128, 128, maps), align_corners=False, padding_mode='zeros').clamp(0, 1)
                    info = {'interpretation': 'zero_displacement_resampling_control_not_an_adversarial_attack'}
                elif kind == 'pgd':
                    attack = torchattacks.PGD(model, eps=method['epsilon'], alpha=method['step_size'], steps=method['steps'], random_start=True)
                    adv = attack(image, labels[index:index+1].to(device))
                    info = {}
                elif kind == 'sraw':
                    adv, maps = sraw(model, image, labels[index:index+1].to(device), method)
                    info = {'displacement': maps.cpu()}
                elif kind == 'smgaa':
                    adv, info = smgaa_one(model, image, label, method, seed=seed, renderer=renderer)
                else:
                    raise ValueError(kind)
                sync(device); elapsed = time.perf_counter()-started
                if not torch.isfinite(adv).all() or adv.min() < 0 or adv.max() > 1:
                    raise ValueError('Invalid attack image')
                if kind == 'pgd' and float((adv-image).abs().max()) > method['epsilon']+1e-6:
                    raise ValueError('PGD budget violation')
                with torch.no_grad():
                    prediction = model(adv).cpu()[0]
                result = {'image': adv.cpu(), 'logits': prediction, 'info': info, 'seed': seed,
                          'binding_sha256': digest, 'method': method, 'generation_seconds': elapsed}
                save_tensor(cached, result)
            row = case_metrics(clean[index:index+1], result['image'], label, logits[index], result['logits'])
            row.update({'id': identity, 'label': label, 'class': dataset.classes[label],
                        'generation_seconds': result['generation_seconds'], 'seed': seed})
            if kind == 'smgaa':
                initial = result['info']['initial_image']
                with torch.no_grad():
                    init_logits = model(initial.to(device)).cpu()[0]
                row['initial_population_success'] = row['clean_correct'] and int(init_logits.argmax()) != label
                row['iterations'] = result['info']['iterations']
            rows.append(row); attacks.append(result['image']); details.append(result['info'])
            if (index+1) % 10 == 0 or index == len(ids)-1:
                print(f'{name} {index+1}/{len(ids)} ASR={sum(r["attack_success"] for r in rows)}/{sum(r["clean_correct"] for r in rows)} time={sum(r["generation_seconds"] for r in rows):.1f}s', flush=True)
        summary[name] = summarize(rows)
        if kind == 'smgaa':
            summary[name]['initial_population_asr_clean_correct'] = sum(r['initial_population_success'] for r in rows)/summary[name]['clean_correct'] if summary[name]['clean_correct'] else None
            summary[name]['mean_iterations'] = float(np.mean([r['iterations'] for r in rows]))
        with (directory/f'{name}_per_sample.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        save_tensor(directory/f'{name}.pt', {'images': torch.cat(attacks), 'labels': labels, 'ids': ids,
                    'binding_sha256': digest, 'method': method, 'details': details, 'per_sample': rows,
                    'attack_target': 'classifier_only; not_adaptive_to_a_detector', 'input_scale': '[0,1]'})
        save_json(directory/'summary.json', summary)
    save_json(directory/'summary.json', summary)
    finish_run(directory, 'complete', completed_methods=list(summary))
    print('RUN_COMPLETE='+str(directory), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir')
    args = parser.parse_args()
    cfg = load_config(args.config)
    directory = resolve_path(args.run_dir) if args.run_dir else create_run(cfg, 'sar-attacks')
    print('RUN_DIR='+str(directory), flush=True)
    try:
        generate(cfg, directory)
    except Exception as exc:
        finish_run(directory, 'failed', error=repr(exc))
        raise
