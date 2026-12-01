"""Reproducible LR layer sweep and paired standard/adaptive evaluation."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts/studies/sar_layer_fusion')]
from advdetect.datasets.cifar import stratified_partition
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import load_config, resolve_path
from research.r013_lr_resnet18_sweep.core import FeatureExtractor, SweepLR, joint_pgd
from run_probe_response import load_model, make_loaders


def atomic_save(payload, path):
    temporary = path.with_suffix('.partial')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_context(config):
    seed_everything(int(config['seed']))
    torch.set_num_threads(int(config.get('cpu_threads', 4)))
    device = choose_device(config.get('device', 'auto'))
    model, metadata = load_model(config, config['dataset']['name'], device)
    loaders, manifest, _ = make_loaders(config, config['dataset']['name'])
    return device, model, metadata, loaders, manifest


def freeze_development_split(config, loaders):
    source = loaders['selection'].dataset
    labels = [int(source[i][1]) for i in range(len(source))]
    epoch, attack = stratified_partition(labels, len(labels) // 2, int(config['seed']) + 701)
    max_count = int(config['study']['development_attack_limit'])
    if len(attack) > max_count:
        positions, _ = stratified_partition([labels[i] for i in attack], max_count, int(config['seed']) + 702)
        attack = [attack[i] for i in positions]
    return {'epoch_selection_positions': epoch, 'attack_selection_positions': attack,
            'source_selection_ids': [int(source[i][2]) for i in range(len(source))]}


def cache_features(config, model, metadata, loaders, manifest):
    layers = config['study']['feature_layers']
    binding = {'model': metadata['checkpoint_sha256'], 'data': manifest, 'layers': layers,
               'slicing': 'flatten_middle_60_percent', 'dtype': 'float32'}
    key = stable_hash(binding)[:20]
    root = resolve_path(config['study']['cache_root']) / key
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'complete.json'
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        if saved['binding_sha256'] != stable_hash(binding):
            raise ValueError('Cache binding differs')
        return root, saved
    extractor = FeatureExtractor(model, layers, config['dataset']['name'])
    device = next(model.parameters()).device
    sizes, dimensions = {}, None
    for split in ('fit', 'selection', 'calibration'):
        source = loaders[split].dataset
        loader = DataLoader(source, batch_size=16, shuffle=False, num_workers=int(config.get('num_workers', 0)))
        memmaps, offset = {}, 0
        rows = {'ids': [], 'labels': [], 'predictions': []}
        started = time.perf_counter()
        with torch.inference_mode():
            for images, labels, ids in loader:
                logits, target, values = extractor(images.to(device))
                if not memmaps:
                    dimensions = {name: int(values[name].shape[1]) for name in layers}
                    for index, name in enumerate(layers):
                        memmaps[name] = np.lib.format.open_memmap(root / f'{split}_layer{index}.npy', mode='w+', dtype=np.float32, shape=(len(source), dimensions[name]))
                    memmaps['target'] = np.lib.format.open_memmap(root / f'{split}_target.npy', mode='w+', dtype=np.float32, shape=(len(source), target.shape[1]))
                end = offset + len(images)
                for name in layers:
                    memmaps[name][offset:end] = values[name].cpu().numpy()
                memmaps['target'][offset:end] = target.cpu().numpy()
                rows['ids'].extend(ids.tolist()); rows['labels'].extend(labels.tolist()); rows['predictions'].extend(logits.argmax(1).cpu().tolist())
                offset = end
                if offset % 4096 == 0:
                    print(f'cache split={split} rows={offset}/{len(source)} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        for value in memmaps.values():
            value.flush()
        del memmaps
        save_json(root / f'{split}_rows.json', rows)
        sizes[split] = len(source)
        print(f'cache finished split={split} rows={offset} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    saved = {'binding_sha256': stable_hash(binding), 'binding': binding, 'dimensions': dimensions, 'sizes': sizes}
    save_json(manifest_path, saved)
    return root, saved


def read_cached(root, split, names, all_names):
    arrays = [np.load(root / f'{split}_layer{all_names.index(name)}.npy', mmap_mode='r') for name in names]
    target = np.load(root / f'{split}_target.npy', mmap_mode='r')
    rows = json.loads((root / f'{split}_rows.json').read_text(encoding='utf-8'))
    return arrays, target, rows


@torch.inference_mode()
def cached_scores(regressor, arrays, targets, indices, device, batch_size=128):
    result = []
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start+batch_size]
        vector = torch.from_numpy(np.concatenate([np.asarray(value[ids]) for value in arrays], 1)).to(device)
        target = torch.from_numpy(np.array(targets[ids], copy=True)).to(device)
        result.append((regressor(vector)-target).square().mean(1).cpu().numpy())
    return np.concatenate(result)


def fit_candidate(config, directory, candidate, detector, cache_root, split):
    name, layers = candidate['name'], candidate['layers']
    all_names = config['study']['feature_layers']
    arrays, targets, rows = read_cached(cache_root, 'fit', layers, all_names)
    val_arrays, val_targets, val_rows = read_cached(cache_root, 'selection', layers, all_names)
    train_indices = np.flatnonzero(np.asarray(rows['labels']) == np.asarray(rows['predictions']))
    val_indices = np.asarray(split['epoch_selection_positions'])
    val_indices = val_indices[np.asarray(val_rows['labels'])[val_indices] == np.asarray(val_rows['predictions'])[val_indices]]
    if not len(train_indices) or not len(val_indices):
        raise ValueError('Empty clean-correct train or epoch selection split')
    regressor, device = detector.regressor, next(detector.parameters()).device
    cfg = config['study']['fit']
    optimizer = torch.optim.Adam(regressor.parameters(), lr=float(cfg['learning_rate']), fused=device.type=='cuda')
    history, best, stale = [], float('inf'), 0
    started = time.perf_counter()
    rng = np.random.default_rng(int(config['seed']))
    checkpoint = directory / f'{name}.pt'
    block_size, batch_size = int(cfg['shuffle_block_size']), int(cfg['batch_size'])
    for epoch in range(1, int(cfg['epochs']) + 1):
        regressor.train()
        blocks = list(range(0, len(train_indices), block_size))
        rng.shuffle(blocks)
        total, count = 0., 0
        for block_start in blocks:
            block = train_indices[block_start:block_start+block_size].copy()
            rng.shuffle(block)
            vector = torch.from_numpy(np.concatenate([np.asarray(value[block]) for value in arrays], 1))
            target = torch.from_numpy(np.array(targets[block], copy=True))
            for begin in range(0, len(block), batch_size):
                x, y = vector[begin:begin+batch_size].to(device), target[begin:begin+batch_size].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = (regressor(x)-y).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite LR fit loss')
                loss.backward(); optimizer.step()
                total += float(loss.detach()) * len(x); count += len(x)
        regressor.eval()
        validation = float(cached_scores(regressor, val_arrays, val_targets, val_indices, device).mean())
        if not np.isfinite(validation):
            raise FloatingPointError('Non-finite LR selection loss')
        row = {'epoch': epoch, 'fit_mse': total/count, 'selection_mse': validation,
               'fit_samples': count, 'selection_samples': len(val_indices), 'elapsed_seconds': time.perf_counter()-started}
        history.append(row)
        save_json(directory / f'{name}_history.json', history)
        print(f'candidate={name} {row}', flush=True)
        if validation < best:
            best, stale = validation, 0
            atomic_save({'regressor': {k:v.detach().cpu() for k,v in regressor.state_dict().items()},
                         'layers': layers, 'input_dim': regressor.net[0].in_features, 'hidden_dim': int(cfg['hidden_dim']),
                         'dataset': config['dataset']['name'], 'best_epoch': epoch, 'selection_mse': best}, checkpoint)
        else:
            stale += 1
        if stale >= int(cfg['patience']):
            break
    del optimizer
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    regressor.load_state_dict(state['regressor'])
    regressor.eval().requires_grad_(False)
    return {'best_epoch': state['best_epoch'], 'best_selection_mse': best, 'epochs_run': len(history),
            'elapsed_seconds': time.perf_counter()-started, 'parameter_count': sum(v.numel() for v in regressor.parameters())}


@torch.inference_mode()
def score_images(detector, images, batch_size=16):
    scores, logits = [], []
    device = next(detector.parameters()).device
    for start in range(0, len(images), batch_size):
        out, score = detector(images[start:start+batch_size].to(device))
        scores.append(score.cpu()); logits.append(out.cpu())
    return torch.cat(scores), torch.cat(logits)


def attack_development(config, model, loader_source, split, directory, device):
    import torchattacks
    source = Subset(loader_source, split['attack_selection_positions'])
    attack = torchattacks.PGD(model, eps=float(config['study']['attack']['epsilon']),
                             alpha=float(config['study']['attack']['step_size']), steps=int(config['study']['attack']['pgd_steps']), random_start=True)
    parts = {name: [] for name in ('originals', 'adversarial', 'labels', 'ids')}
    loader = DataLoader(source, batch_size=16, shuffle=False, num_workers=0)
    for images, labels, ids in loader:
        adv = attack(images.to(device), labels.to(device)).detach().cpu()
        for key, value in (('originals', images), ('adversarial', adv), ('labels', labels), ('ids', ids)):
            parts[key].append(value)
    pair = {key: torch.cat(value) for key,value in parts.items()}
    atomic_save(pair, directory / 'development_pgd.pt')
    return pair


def sweep(config, directory):
    device, model, metadata, loaders, manifest = load_context(config)
    split = freeze_development_split(config, loaders)
    save_json(directory / 'development_split.json', split)
    save_json(directory / 'data_manifest.json', manifest)
    save_json(directory / 'classifier.json', metadata)
    cache_root, cache = cache_features(config, model, metadata, loaders, manifest)
    save_json(directory / 'cache_binding.json', {'path': str(cache_root), 'manifest': cache})
    pair = attack_development(config, model, loaders['selection'].dataset, split, directory, device)
    results = []
    for index, candidate in enumerate(config['study']['candidates']):
        seed_everything(int(config['seed']))
        dim = sum(cache['dimensions'][name] for name in candidate['layers'])
        detector = SweepLR(model, candidate['layers'], config['dataset']['name'], dim, int(config['study']['fit']['hidden_dim'])).to(device)
        print(f'fit candidate={candidate["name"]} input_dim={dim} params={sum(p.numel() for p in detector.regressor.parameters())}', flush=True)
        training = fit_candidate(config, directory, candidate, detector, cache_root, split)
        arrays, targets, rows = read_cached(cache_root, 'calibration', candidate['layers'], config['study']['feature_layers'])
        positions = np.arange(len(targets))
        dev_scores = cached_scores(detector.regressor, arrays, targets, positions, device)
        # All-normal calibration; report clean-correct separately for LR paper metrics.
        calibration = calibrate_threshold(dev_scores, float(config['study']['target_fpr']))
        clean_scores, clean_logits = score_images(detector, pair['originals'])
        adv_scores, adv_logits = score_images(detector, pair['adversarial'])
        metrics = detection_metrics(clean_scores.numpy(), adv_scores.numpy(), clean_logits.argmax(1).numpy(), adv_logits.argmax(1).numpy(), pair['labels'].numpy(), calibration)
        metrics['clean_correct_fpr'] = float((clean_scores[clean_logits.argmax(1).eq(pair['labels'])] > calibration['threshold']).float().mean())
        results.append({'candidate': candidate, 'training': training, 'development_calibration': calibration, 'development_pgd': metrics})
        save_json(directory / 'sweep_results.json', results)
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        del detector
        gc.collect(); torch.cuda.empty_cache()
    ranked = sorted(results, key=lambda r:(-r['development_pgd']['tpr_on_successful_attacks'], -r['development_pgd']['auroc_paper_protocol'], r['training']['parameter_count']))
    winner = ranked[0]
    freeze = {'winner': winner['candidate']['name'], 'layers': winner['candidate']['layers'],
              'selection_rule': 'development PGD TPR at 5% all-normal development threshold; then paper AUROC; then parameter count',
              'ranked_candidates': [item['candidate']['name'] for item in ranked], 'classifier_sha256': metadata['checkpoint_sha256'],
              'checkpoint_sha256': sha256_file(directory / f'{winner["candidate"]["name"]}.pt'),
              'scope': 'best within four prespecified candidates, selected only on development attacks; exploratory study'}
    save_json(directory / 'frozen_selection.json', freeze)
    finish_run(directory, 'sweep_complete', winner=freeze['winner'])
    print('FROZEN ' + json.dumps(freeze, ensure_ascii=False), flush=True)


def restored(config, directory):
    device, model, metadata, loaders, manifest = load_context(config)
    freeze = json.loads((directory / 'frozen_selection.json').read_text(encoding='utf-8'))
    if freeze['classifier_sha256'] != metadata['checkpoint_sha256']:
        raise ValueError('Classifier binding changed')
    checkpoint = directory / f'{freeze["winner"]}.pt'
    if sha256_file(checkpoint) != freeze['checkpoint_sha256']:
        raise ValueError('Frozen detector changed')
    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    detector = SweepLR(model, payload['layers'], config['dataset']['name'], payload['input_dim'], payload['hidden_dim']).to(device)
    detector.regressor.load_state_dict(payload['regressor'])
    detector.eval().requires_grad_(False)
    return device, detector, metadata, loaders, freeze


def saved_attack(config, attack_name, source, evaluation_ids):
    path = resolve_path(config['study']['evaluation_caches'][attack_name])
    pair = torch.load(path, map_location='cpu', weights_only=True)
    if pair['ids'].tolist() != evaluation_ids:
        raise ValueError('Attack IDs differ from frozen evaluation split')
    expected_labels = torch.tensor([int(source[i][1]) for i in evaluation_ids])
    if not torch.equal(pair['labels'], expected_labels):
        raise ValueError('Attack labels differ from dataset')
    for start in range(0, len(evaluation_ids), 64):
        original = torch.stack([source[i][0] for i in evaluation_ids[start:start+64]])
        if not torch.equal(original, pair['originals'][start:start+64]):
            raise ValueError('Attack original pixels differ from current dataset')
    epsilon = float(config['study']['attack']['epsilon'])
    linf = (pair['originals'] - pair['adversarial']).abs().flatten(1).amax(1)
    if linf.max() > epsilon+1e-6 or pair['adversarial'].min()<0 or pair['adversarial'].max()>1:
        raise ValueError('Cached attack violates raw pixel bounds')
    return pair, {'path': str(path), 'sha256': sha256_file(path), 'verified_ids_labels_original_pixels_and_linf': True, 'max_linf': float(linf.max())}


def final_evaluate(config, directory):
    device, detector, metadata, loaders, freeze = restored(config, directory)
    partition = json.loads(resolve_path(config['study']['target_partition']).read_text(encoding='utf-8'))
    cal_ids, eval_ids = partition['calibration_ids'], partition['evaluation_ids']
    if set(cal_ids) & set(eval_ids):
        raise ValueError('Calibration/evaluation overlap')
    source = loaders['test'].dataset
    if sorted(cal_ids+eval_ids) != list(range(len(source))):
        raise ValueError('Target split does not partition source dataset')
    cal_images = torch.stack([source[i][0] for i in cal_ids])
    cal_scores, _ = score_images(detector, cal_images)
    calibration = calibrate_threshold(cal_scores.numpy(), float(config['study']['target_fpr']))
    save_json(directory / 'target_calibration.json', {'calibration': calibration, 'calibration_ids': cal_ids, 'evaluation_ids': eval_ids,
              'scope': 'disjoint target-domain calibration; previously inspected source dataset, exploratory only'})
    output = {}
    for attack_name in ('pgd', 'autoattack'):
        pair, provenance = saved_attack(config, attack_name, source, eval_ids)
        clean_scores, clean_logits = score_images(detector, pair['originals'])
        adv_scores, adv_logits = score_images(detector, pair['adversarial'])
        if 'clean_logits' in pair and not torch.equal(clean_logits.argmax(1), pair['clean_logits'].argmax(1)):
            raise ValueError('Cached clean predictions do not match classifier')
        if not torch.equal(adv_logits.argmax(1), pair['adversarial_logits'].argmax(1)):
            raise ValueError('Cached adversarial predictions do not match classifier')
        metrics = detection_metrics(clean_scores.numpy(), adv_scores.numpy(), clean_logits.argmax(1).numpy(), adv_logits.argmax(1).numpy(), pair['labels'].numpy(), calibration)
        correct = clean_logits.argmax(1).eq(pair['labels'])
        metrics['clean_correct_fpr'] = float((clean_scores[correct] > calibration['threshold']).float().mean())
        output[attack_name] = {'metrics': metrics, 'provenance': provenance}
        atomic_save({'ids': pair['ids'], 'labels': pair['labels'], 'clean_predictions': clean_logits.argmax(1),
                     'adversarial_predictions': adv_logits.argmax(1), 'clean_scores': clean_scores, 'adversarial_scores': adv_scores}, directory / f'final_{attack_name}_scores.pt')
        save_json(directory / 'final_standard_metrics.json', output)
        print(f'FINAL {attack_name} {json.dumps(metrics)}', flush=True)
        del pair; gc.collect()
    finish_run(directory, 'standard_evaluation_complete')


def adaptive(config, directory):
    device, detector, metadata, loaders, freeze = restored(config, directory)
    cal = json.loads((directory / 'target_calibration.json').read_text(encoding='utf-8'))
    ids = cal['evaluation_ids']
    pair, provenance = saved_attack(config, 'pgd', loaders['test'].dataset, ids)
    limit = int(getattr(adaptive, '_limit', 0))
    if limit > 0:
        keep = list(range(min(limit, len(ids))))
        ids = [ids[i] for i in keep]
        pair = {key: (value[keep] if torch.is_tensor(value) and len(value) == len(cal['evaluation_ids']) else value)
                for key, value in pair.items()}
    cfg = config['study']['adaptive']
    out = directory / ('adaptive' if limit <= 0 else f'adaptive_limit_{limit}')
    out.mkdir(exist_ok=True)
    started = time.perf_counter()
    batch_size = int(cfg['batch_size'])
    for start in range(0, len(ids), batch_size):
        path = out / f'batch_{start:06d}.pt'
        if path.is_file():
            old = torch.load(path, weights_only=True, map_location='cpu')
            if old['ids'].tolist() != ids[start:start+batch_size] or old['detector_sha256'] != freeze['checkpoint_sha256']:
                raise ValueError('Adaptive resume binding mismatch')
            continue
        x = pair['originals'][start:start+batch_size].to(device)
        y = pair['labels'][start:start+batch_size].to(device)
        warm = pair['adversarial'][start:start+batch_size].to(device)
        adv, logits, scores, trace = joint_pgd(detector, x, y, warm, cal['calibration'], cfg, int(config['seed']) + start*997)
        with torch.inference_mode():
            clean_logits, clean_scores = detector(x)
            verified_logits, verified_scores = detector(adv)
        torch.testing.assert_close(verified_scores, scores)
        if not torch.equal(verified_logits.argmax(1), logits.argmax(1)):
            raise ValueError('Witness recheck prediction mismatch')
        atomic_save({'ids': pair['ids'][start:start+batch_size], 'labels': y.cpu(), 'originals': x.cpu(), 'adversarial': adv.cpu(),
                     'clean_logits': clean_logits.cpu(), 'clean_scores': clean_scores.cpu(),
                     'adversarial_logits': verified_logits.cpu(), 'adversarial_scores': verified_scores.cpu(),
                     'trace': trace, 'detector_sha256': freeze['checkpoint_sha256']}, path)
        print(f'adaptive rows={min(start+batch_size,len(ids))}/{len(ids)} accepted_errors={trace["accepted_errors"]}/{len(x)} gradient_batches={trace["gradient_update_batches"]} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    batches = [torch.load(out / f'batch_{start:06d}.pt', weights_only=True, map_location='cpu') for start in range(0,len(ids),batch_size)]
    fields = {key: torch.cat([item[key] for item in batches]) for key in ('ids','labels','clean_logits','clean_scores','adversarial_logits','adversarial_scores')}
    if fields['ids'].tolist() != ids:
        raise ValueError('Incomplete adaptive evaluation')
    metrics = detection_metrics(fields['clean_scores'].numpy(), fields['adversarial_scores'].numpy(), fields['clean_logits'].argmax(1).numpy(), fields['adversarial_logits'].argmax(1).numpy(), fields['labels'].numpy(), cal['calibration'])
    correct = fields['clean_logits'].argmax(1).eq(fields['labels'])
    metrics['clean_correct_fpr'] = float((fields['clean_scores'][correct] > cal['calibration']['threshold']).float().mean())
    save_json(directory / ('final_adaptive_metrics.json' if limit <= 0 else f'adaptive_limit_{limit}_metrics.json'), {'metrics': metrics, 'protocol': cfg, 'gradient_update_batches': sum(item['trace']['gradient_update_batches'] for item in batches),
              'scope': 'exploratory white-box targeted PGD union with standard PGD warm starts; not a robustness certificate', 'elapsed_seconds': time.perf_counter()-started})
    print('ADAPTIVE FINAL ' + json.dumps(metrics), flush=True)
    finish_run(directory, 'complete')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['sweep','evaluate','adaptive'])
    parser.add_argument('--config')
    parser.add_argument('--run')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'sweep':
        config = load_config(args.config)
        directory = create_run(config, 'lr-layer-sweep-' + config['dataset']['name'])
        print(f'run={directory}', flush=True)
        (directory / 'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
        (directory / 'core_snapshot.py').write_bytes((ROOT / 'research/r013_lr_resnet18_sweep/core.py').read_bytes())
    else:
        directory = resolve_path(args.run)
        config = load_config(directory / 'config.yaml')
    try:
        if args.command == 'adaptive':
            adaptive._limit = args.limit
        {'sweep': sweep, 'evaluate': final_evaluate, 'adaptive': adaptive}[args.command](config, directory)
    except Exception as exc:
        finish_run(directory, 'failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
