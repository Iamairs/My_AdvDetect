"""冻结分类器的局部预测一致性必要条件检查，不评价新检测器。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from advdetect.attacks.standard.library import build_attack
from advdetect.datasets.cifar import build_data, make_loader
from advdetect.models.classifier import load_classifier
from advdetect.utils.artifacts import (
    choose_device, create_run, finish_run, save_json, seed_everything, sha256_file,
)
from advdetect.utils.config import load_config, resolve_path


def run(config, directory):
    started = time.perf_counter()
    seed_everything(int(config['seed']))
    torch.set_num_threads(int(config['cpu_threads']))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = choose_device(config['device'])
    checkpoint = resolve_path(config['model']['checkpoint'])
    before = sha256_file(checkpoint)
    model, meta = load_classifier(config, device)
    data, manifest = build_data(config)
    save_json(directory / 'splits.json', manifest)
    (directory / 'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    cfg = config['probe']
    interior_scale = float(cfg['candidate_interior_scale'])
    if not 0 < interior_scale < 1:
        raise ValueError('candidate_interior_scale must lie strictly between zero and one')
    attack = build_attack(model, cfg['attack'])
    rows, saved = [], []
    for x, y, ids in make_loader(data[cfg['split']], config):
        x = x.to(device)
        with torch.no_grad():
            original_logits = model(x)
            original_prediction = original_logits.argmax(1)
        candidates, candidate_logits = [], []
        for _ in range(int(cfg['restarts'])):
            # Deliberately attack the original prediction, including clean errors:
            # local prediction constancy is the property being checked here.
            candidate = attack(x.clone(), original_prediction)
            candidate = (x + interior_scale * (candidate - x)).clamp(0, 1).detach()
            delta = (candidate.double() - x.double()).abs().flatten(1).amax(1)
            if bool((delta > float(cfg['attack']['epsilon'])).any()):
                raise ValueError('Candidate violates Linf budget')
            if candidate.min() < 0 or candidate.max() > 1:
                raise ValueError('Candidate violates raw input range')
            with torch.no_grad():
                logits = model(candidate)
            candidates.append(candidate.cpu())
            candidate_logits.append(logits.cpu())
        predictions = torch.stack(candidate_logits).argmax(2)
        clean = original_prediction.cpu()
        changed = predictions.ne(clean[None]).any(0)
        correct = clean.eq(y)
        for i, sample_id in enumerate(ids.tolist()):
            rows.append({'id': sample_id, 'label': int(y[i]),
                         'clean_prediction': int(clean[i]), 'clean_correct': bool(correct[i]),
                         'found_prediction_change': bool(changed[i]),
                         'candidate_predictions': predictions[:, i].tolist()})
        saved.append({'originals': x.cpu(), 'labels': y, 'ids': ids,
                      'original_logits': original_logits.cpu(),
                      'candidates': torch.stack(candidates),
                      'candidate_logits': torch.stack(candidate_logits)})
        print(f'processed={len(rows)} found_changes={sum(r["found_prediction_change"] for r in rows)}', flush=True)
    after = sha256_file(checkpoint)
    if after != before:
        raise ValueError('Classifier checkpoint changed')
    summary = {
        'scope': 'development diagnostic; no detector trained or evaluated',
        'sample_count': len(rows),
        'clean_correct': sum(r['clean_correct'] for r in rows),
        'found_prediction_change': sum(r['found_prediction_change'] for r in rows),
        'found_change_among_clean_correct': sum(r['clean_correct'] and r['found_prediction_change'] for r in rows),
        'radius': float(cfg['attack']['epsilon']),
        'classifier_sha256': before, 'checkpoint_unchanged': True,
        'model_metadata': meta, 'sample_source': f'train/{cfg["split"]}',
        'classifier_training_split_verified': False,
        'candidate_policy': 'union of final candidates from configured restarts; not all trajectory points',
        'interpretation': 'Found changes disprove local prediction constancy for these inputs; remaining inputs are not certified.',
        'elapsed_seconds': time.perf_counter() - started,
    }
    torch.save(saved, directory / 'candidates.pt')
    save_json(directory / 'per_sample.json', rows)
    save_json(directory / 'summary.json', summary)
    finish_run(directory, 'complete', summary=summary)
    print(summary, flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiments/studies/single_model_directions/cifar10_local_stability_probe.yaml')
    args = parser.parse_args()
    config = load_config(args.config)
    directory = create_run(config, 'local-stability-probe')
    print(f'run={directory}', flush=True)
    try:
        run(config, directory)
    except Exception as exc:
        finish_run(directory, 'failed', error=repr(exc))
        raise
