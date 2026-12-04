"""Resumable MSTAR experiment; no test data is used to select detectors."""
from __future__ import annotations

import copy
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from advdetect.attacks.standard.sar import sraw, tps_grid
from advdetect.detectors.baselines.sar import EnergyDetector, FeatureSqueezingDetector, LIDDetector, MahalanobisDetector, stage_features
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.artifacts import save_json, seed_everything, sha256_file, stable_hash
from advdetect.utils.config import resolve_path
from research.r013_lr_resnet18_sweep.core import SweepLR, joint_pgd
from .core import CSRDAdapter, audit_sources, load_data, load_model, paired_metrics, stack_data, stratified_take
from .dofa import DoFADetector


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    torch.save(payload, temp)
    temp.replace(path)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def collect(model_or_detector, images, device, batch=24, detector=True):
    logits, scores = [], []
    for start in range(0, len(images), batch):
        result = model_or_detector(images[start:start + batch].to(device))
        if detector:
            out, value = result
            if not torch.isfinite(value).all():
                raise FloatingPointError('Nonfinite detector score')
            scores.append(value.detach().cpu())
        else:
            out = result
        logits.append(out.detach().cpu())
    return torch.cat(logits), torch.cat(scores) if scores else None


def audit_raw(config, sources):
    from advdetect.datasets.phoenix import read_display_amplitude
    root = resolve_path(config['dataset']['root'])
    manifest = json.loads((root / 'conversion_manifest.json').read_text(encoding='utf-8'))
    records = manifest['records']
    chosen = stratified_take([manifest['class_to_index'][r['class']] for r in records], 30, 20261106)
    low, high = manifest['display_clip_db']
    errors = []
    for index in chosen:
        item = records[index]
        path = resolve_path(config['dataset']['raw_root']) / item['source']
        amplitude = read_display_amplitude(path)
        db = 20 * np.log10(np.maximum(amplitude, 1e-12))
        gray = np.rint(np.clip((db - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(gray).resize((128, 128), Image.Resampling.LANCZOS)
        saved = np.asarray(Image.open(root / item['output']))
        error = int(np.abs(np.asarray(image).astype(int) - saved.astype(int)).max())
        errors.append(error)
    if max(errors) != 0:
        raise ValueError(f'Raw amplitude -> PNG audit failed: max={max(errors)}')
    return {'samples': len(chosen), 'max_png_pixel_error': max(errors),
            'second_plane_interpretation': 'not_assumed; no_echo_or_complex_attack_claim'}


def prepare(config, directory, device):
    data, sources, manifest = load_data(config)
    model, metadata = load_model(config, device)
    audit = audit_sources(config, sources, manifest)
    audit['raw_amplitude_check'] = audit_raw(config, sources)
    from research.mechanisms.common import StageBackbone
    x = torch.stack([sources['test'][i][0] for i in range(2)]).to(device)
    with torch.no_grad():
        torch.testing.assert_close(model(x), StageBackbone(model).forward(x)[0])
    metadata['stage_forward_equivalence'] = True
    save_json(directory / 'data_manifest.json', manifest)
    save_json(directory / 'data_audit.json', audit)
    save_json(directory / 'classifier.json', metadata)
    print('DATA_AUDIT ' + json.dumps({'counts': manifest['counts'], **audit}, ensure_ascii=False), flush=True)
    return data, sources, manifest, model, metadata


def attack_name(kind, epsilon):
    return f'{kind}_{round(epsilon * 255):d}px'


def generate_attack(model, images, labels, config, name, device):
    """Full classifier attacks, all in raw [0,1] input coordinates."""
    import torchattacks
    kind = name.split('_')[0]
    epsilon = float(name.split('_')[1][:-2]) / 255 if kind != 'sraw' else None
    batch = int(config['attack']['batch_size'])
    values, controls, autoattack_batch_seeds = [], [], []
    started = time.perf_counter()
    for start in range(0, len(images), batch):
        x, y = images[start:start + batch].to(device), labels[start:start + batch].to(device)
        if kind == 'sraw':
            candidate, control = sraw(model, x, y, config['attack']['sraw'])
            controls.append(control.cpu())
        elif kind == 'autoattack':
            # torchattacks otherwise seeds its components from wall-clock time.
            # Record each actual component seed without modifying old caches.
            component_seed = int(config['seed']) + sum(ord(c) for c in name) + start
            autoattack_batch_seeds.append({'start': start, 'end': min(start + batch, len(images)), 'seed': component_seed})
            attacker = torchattacks.AutoAttack(model, norm='Linf', eps=epsilon, version='standard', n_classes=10,
                                              seed=component_seed, verbose=False)
            candidate = attacker(x, y).detach()
        else:
            best, best_loss, best_wrong = x.clone(), x.new_full((len(x),), -torch.inf), torch.zeros(len(x), device=device, dtype=torch.bool)
            for _ in range(int(config['attack']['pgd_restarts'])):
                attacker = torchattacks.PGD(model, eps=epsilon, alpha=float(config['attack']['pgd_step_size']),
                                          steps=int(config['attack']['pgd_steps']), random_start=True)
                generated = attacker(x, y).detach()
                with torch.no_grad():
                    logits = model(generated)
                    wrong, loss = logits.argmax(1).ne(y), F.cross_entropy(logits, y, reduction='none')
                    choose = (wrong & ~best_wrong) | ((wrong == best_wrong) & (loss > best_loss))
                    best[choose], best_loss[choose], best_wrong[choose] = generated[choose], loss[choose], wrong[choose]
            candidate = best
        if not torch.isfinite(candidate).all() or candidate.min() < 0 or candidate.max() > 1:
            raise ValueError('Attack violates finite [0,1] input bounds')
        if epsilon is not None and float((candidate - x).abs().max()) > epsilon + 1e-6:
            raise ValueError('Attack violates Linf budget')
        values.append(candidate.cpu())
        if start == 0 or (start + batch) % (batch * 20) == 0 or start + batch >= len(images):
            print(f'{name}: {min(start + batch, len(images))}/{len(images)} seconds={time.perf_counter()-started:.1f}', flush=True)
    payload = {'images': torch.cat(values), 'controls': torch.cat(controls) if controls else None,
               'seconds': time.perf_counter() - started, 'threat': 'TPS_control_point_displacement' if kind == 'sraw' else 'Linf_[0,1]'}
    if kind == 'autoattack':
        payload.update(autoattack_seed_policy='master_seed_plus_name_codepoints_plus_batch_start',
                       autoattack_batch_seeds=autoattack_batch_seeds)
    return payload


def attack_cache(model, images, labels, ids, config, directory, name, device, metadata, allow_legacy=False):
    path = directory / 'attacks' / f'{name}.pt'
    binding = {'classifier': metadata['sha256'], 'ids': ids.tolist(), 'labels': labels.tolist(),
               'original_sha256': stable_hash([list(images.shape), __import__('hashlib').sha256(images.numpy().tobytes()).hexdigest()]),
               'attack_config': config['attack'], 'seed': config['seed'], 'name': name}
    digest = stable_hash(binding)
    if path.is_file():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['binding_sha256'] != digest:
            raise ValueError('Attack cache binding mismatch: ' + str(path))
        return saved
    if allow_legacy and config['attack'].get('reuse_legacy_autoattack', False) and name == 'autoattack_8px':
        legacy = resolve_path(config['attack']['legacy_autoattack'])
        if legacy.is_file():
            saved = torch.load(legacy, map_location='cpu', weights_only=True)
            positions = {int(identity): i for i, identity in enumerate(saved['ids'])}
            if all(int(i) in positions for i in ids):
                order = torch.tensor([positions[int(i)] for i in ids])
                if not torch.equal(saved['labels'][order], labels) or not torch.equal(saved['originals'][order], images):
                    raise ValueError('Legacy AutoAttack data/label/ID mismatch')
                recalculated, _ = collect(model, images, device, detector=False)
                try:
                    torch.testing.assert_close(recalculated, saved['clean_logits'][order], atol=2e-5, rtol=2e-5)
                except AssertionError:
                    # Batch/kernel precision can change logits. Do not relax the
                    # cache audit based on desired results: regenerate standard AA.
                    save_json(directory / 'legacy_autoattack_rejected.json', {
                        'path': str(legacy), 'reason': 'strict_clean_logits_mismatch',
                        'max_absolute_error': float((recalculated-saved['clean_logits'][order]).abs().max()),
                        'action': 'regenerate_standard_AutoAttack_with_current_classifier'})
                    print('Legacy AutoAttack logits audit rejected; regenerating full standard AA',flush=True)
                    saved = None
                if saved is None:
                    seed_everything(int(config['seed']) + sum(ord(c) for c in name))
                    payload = generate_attack(model, images, labels, config, name, device)
                    payload.update(binding_sha256=digest,binding=binding)
                    atomic_save(payload,path)
                    return payload
                adversarial = saved['adversarial'][order]
                if adversarial.dtype != torch.float32 or adversarial.min() < 0 or adversarial.max() > 1 or (adversarial-images).abs().max() > 8/255 + 1e-6:
                    raise ValueError('Legacy AutoAttack invalid dtype/range/budget')
                payload = {'images': adversarial, 'controls': None, 'seconds': 0.,
                           'threat': 'Linf_[0,1]', 'legacy_cache': str(legacy), 'legacy_sha256': sha256_file(legacy),
                           'legacy_logits_verified_against_classifier': True,
                           'autoattack_seed_policy': 'legacy_cache_unknown',
                           'binding_sha256': digest, 'binding': binding}
                atomic_save(payload, path)
                print(f'{name}: audited {len(images)} legacy standard-AA float32 samples', flush=True)
                return payload
    seed_everything(int(config['seed']) + sum(ord(c) for c in name))
    payload = generate_attack(model, images, labels, config, name, device)
    payload.update(binding_sha256=digest, binding=binding)
    atomic_save(payload, path)
    return payload


def score_vector(method, images, device, batch=24):
    result = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            result.append(method.vector(images[start:start + batch].to(device))[1].cpu())
    return torch.cat(result)


def fit_methods(config, directory, data, model, metadata, device):
    path = directory / 'frozen_detectors.pt'
    if path.is_file():
        saved = torch.load(path, map_location=device, weights_only=False)
        if saved['classifier_sha256'] != metadata['sha256'] or saved['config_sha256'] != stable_hash(config):
            raise ValueError('Frozen detector config/model changed')
        saved['methods']['LR'] = restore_lr(config, saved['methods']['FS'].model, metadata, device)
        return saved['methods'], saved['ablations'], saved['selection']
    cfg = config['detectors']
    fit_x, fit_y, fit_ids = stack_data(data['supervised_fit'])
    dev_x, dev_y, dev_ids = stack_data(data['development'])
    fit_adv = attack_cache(model, fit_x, fit_y, fit_ids, config, directory / 'fit', 'pgd_8px', device, metadata)['images']
    dev_adv = attack_cache(model, dev_x, dev_y, dev_ids, config, directory / 'development', 'pgd_8px', device, metadata)['images']
    source_cal_x, _, _ = stack_data(data['source_calibration'])
    methods = {'FS': FeatureSqueezingDetector(model, **cfg['fs']), 'ED': EnergyDetector(model, **cfg['energy'])}
    all_x, all_y, all_ids = stack_data(data['fit'])
    stages, features = list(range(1, 5)), [[] for _ in range(4)]
    with torch.no_grad():
        for start in range(0, len(all_x), int(config['batch_size'])):
            _, values = stage_features(model, all_x[start:start+int(config['batch_size'])].to(device), stages)
            for chunks, value in zip(features, values):
                chunks.append(value.cpu())
    features = [torch.cat(v) for v in features]
    md = MahalanobisDetector(model, **cfg['md'])
    md.fit_features([features[i-1] for i in md.stages], all_y, len(model.classes))
    md_fit = score_vector(md, all_x, device)
    md.scales = md_fit.mean(0).clamp_min(1e-6)
    methods['MD'] = md
    lid = LIDDetector(model, stages=cfg['lid']['stages'], neighbors=cfg['lid']['neighbors'])
    excluded = set(fit_ids.tolist())
    reference_ids = [i for i in all_ids.tolist() if i not in excluded]
    rng = np.random.default_rng(int(config['seed']))
    rng.shuffle(reference_ids)
    reference_ids = reference_ids[:int(cfg['lid']['reference_size'])]
    lid.references = [features[s-1][reference_ids].to(device) for s in lid.stages]
    seed_everything(int(config['seed']))
    noisy = (fit_x + torch.randn_like(fit_x) * float(cfg['lid']['noise_std'])).clamp(0, 1)
    lid_values = score_vector(lid, torch.cat([fit_x, noisy, fit_adv]), device).numpy()
    lid.fit_linear(lid_values, np.r_[np.zeros(len(fit_x)*2), np.ones(len(fit_x))], config['seed'])
    methods['LID'] = lid
    save_json(directory / 'lid_reference_ids.json', {'ids': reference_ids, 'supervised_fit_excluded': True})
    lr_path = resolve_path(cfg['lr']['checkpoint'])
    payload = torch.load(lr_path, map_location='cpu', weights_only=True)
    methods['LR'] = restore_lr(config, model, metadata, device)
    save_json(directory / 'lr_provenance.json', {'checkpoint': str(lr_path), 'sha256': sha256_file(lr_path),
              'layers': payload['layers'], 'policy': 'reuse_previously_frozen_development_selection'})
    ablations, records = {}, []
    for grid in config['optimization']['spatial_grids']:
        for layers in config['optimization']['layer_combinations']:
            key = 'CSRD_l' + ''.join(str(s) for s in layers) + f'_g{grid}'
            shared = copy.deepcopy(config['shared'])
            shared.update(stages=layers, spatial_grid=grid, layer_weights=[1/len(layers)]*len(layers))
            detector = CSRDAdapter(model, shared, device)
            detector.fit(data['fit'], config)
            _, cal_scores = collect(detector, source_cal_x, device)
            threshold = float(calibrate_threshold(cal_scores.numpy(), config['evaluation']['target_fpr'])['threshold'])
            cl, cs = collect(detector, dev_x, device)
            al, ads = collect(detector, dev_adv, device)
            metrics = paired_metrics(cs, ads, dev_y, cl, al, threshold)
            record = {'name': key, 'stages': layers, 'spatial_grid': grid, 'metrics': metrics}
            records.append(record)
            ablations[key] = detector
            print(f'CSRD development {key}: AUROC={metrics["auroc_all"]:.4f} TPR={metrics["tpr_successful"]}', flush=True)
    winner = max(records, key=lambda r: (r['metrics']['auroc_all'], r['metrics']['tpr_successful'] or 0))
    methods['CSRD'] = ablations['CSRD_l234_g1']
    methods['CSRD_selected'] = ablations[winner['name']]
    selection = {'winner': winner['name'], 'source': '17degree_development_PGD_only', 'candidates': records,
                 'test_used_for_selection': False}
    save_json(directory / 'frozen_csrd_selection.json', selection)
    dofa = DoFADetector(model, cfg['dofa'])
    dofa_info = dofa.fit_search(torch.cat([fit_x, fit_adv]), np.r_[np.zeros(len(fit_x)), np.ones(len(fit_x))],
                              torch.cat([dev_x, dev_adv]), np.r_[np.zeros(len(dev_x)), np.ones(len(dev_x))],
                              config['seed'], device)
    methods['DoFA'] = dofa
    save_json(directory / 'dofa_search.json', dofa_info)
    for detector in methods.values():
        detector.eval().requires_grad_(False)
    # The upstream LR module is dynamically imported and not pickle-importable.
    # Keep its immutable checkpoint binding; reconstruct via state_dict on resume.
    atomic_save({'methods': {k:v for k,v in methods.items() if k != 'LR'}, 'ablations': ablations, 'selection': selection,
                 'classifier_sha256': metadata['sha256'], 'config_sha256': stable_hash(config)}, path)
    return methods, ablations, selection


def restore_lr(config, model, metadata, device):
    cfg = config['detectors']['lr']
    if metadata['sha256'] != cfg['classifier_sha256']:
        raise ValueError('Existing LR belongs to a different classifier')
    lr_path = resolve_path(cfg['checkpoint'])
    if cfg.get('checkpoint_sha256') and sha256_file(lr_path) != cfg['checkpoint_sha256']:
        raise ValueError('Frozen LR checkpoint SHA256 changed')
    payload = torch.load(lr_path, map_location='cpu', weights_only=True)
    detector = SweepLR(model, payload['layers'], 'mstar_soc', payload['input_dim'], payload['hidden_dim']).to(device)
    detector.regressor.load_state_dict(payload['regressor'])
    return detector.eval().requires_grad_(False)


def score_and_calibrate(config, directory, methods, data, device):
    score_path = directory / 'normal_scores.pt'
    if score_path.is_file():
        saved = torch.load(score_path, map_location='cpu', weights_only=False)
        return saved['scores'], saved['thresholds']
    scores, thresholds = {}, {}
    for name, method in methods.items():
        scores[name], thresholds[name] = {}, {}
        batch = 4 if name == 'DoFA' else int(config['batch_size'])
        for role in ('source_calibration', 'target_calibration', 'evaluation'):
            images, labels, ids = stack_data(data[role])
            logits, values = collect(method, images, device, batch)
            scores[name][role] = {'logits': logits, 'scores': values, 'labels': labels, 'ids': ids}
            if role != 'evaluation':
                info = calibrate_threshold(values.numpy(), config['evaluation']['target_fpr'])
                info['score_scale'] = max(float(values.std(unbiased=False)), 1e-8)
                thresholds[name][role] = info
        print(f'{name} clean: source-FPR={float((scores[name]["evaluation"]["scores"]>thresholds[name]["source_calibration"]["threshold"]).float().mean()):.3f}, target-FPR={float((scores[name]["evaluation"]["scores"]>thresholds[name]["target_calibration"]["threshold"]).float().mean()):.3f}', flush=True)
    atomic_save({'scores': scores, 'thresholds': thresholds}, score_path)
    save_json(directory / 'thresholds.json', thresholds)
    return scores, thresholds


def standard_evaluation(config, directory, methods, data, device, model, metadata, normal, thresholds):
    images, labels, ids = stack_data(data['evaluation'])
    names = [attack_name(kind, eps) for eps in config['attack']['budgets'] for kind in ('pgd', 'autoattack')] + ['sraw']
    rows = []
    for name in names:
        attack = attack_cache(model, images, labels, ids, config, directory, name, device, metadata, allow_legacy=True)
        score_path = directory / 'scores' / f'{name}.pt'
        results = torch.load(score_path, map_location='cpu', weights_only=False) if score_path.is_file() else {}
        for method_name, detector in methods.items():
            if method_name not in results:
                started = time.perf_counter()
                logits, scores = collect(detector, attack['images'], device, 4 if method_name == 'DoFA' else config['batch_size'])
                results[method_name] = {'logits': logits, 'scores': scores, 'seconds': time.perf_counter() - started}
                atomic_save(results, score_path)
            for protocol in ('source_calibration', 'target_calibration'):
                metrics = paired_metrics(normal[method_name]['evaluation']['scores'], results[method_name]['scores'], labels,
                                         normal[method_name]['evaluation']['logits'], results[method_name]['logits'],
                                         thresholds[method_name][protocol]['threshold'])
                rows.append({'method': method_name, 'attack': name, 'calibration': protocol, **metrics})
            print(f'{name} {method_name}: AUROC={metrics["auroc_all"]:.4f}, TPR={metrics["tpr_successful"]}, FPR={metrics["clean_fpr_all"]}', flush=True)
        del attack
        gc.collect()
    save_json(directory / 'standard_metrics.json', rows)
    return rows


def refine_low_scores(detector, originals, labels, warm, calibration, config):
    """Unhinged score refinement after joint PGD; retain successful errors.

    A joint attack that stops just below tau can look good in ranking AUROC.
    This additional search continues reducing the actual detector score.
    """
    from research.r013_lr_resnet18_sweep.core import update_candidates
    with torch.no_grad():
        best = warm.clone()
        best_logits, best_scores = detector(best)
    scale = max(float(calibration['score_scale']), 1e-8)
    epsilon = float(config['epsilon'])
    for restart in range(int(config.get('score_only_restarts', 1))):
        current = best.clone() if restart == 0 else (originals + torch.empty_like(originals).uniform_(-epsilon, epsilon)).clamp(0, 1)
        for step in range(int(config.get('score_only_steps', 0)) + 1):
            with torch.no_grad():
                logits, scores = detector(current)
                update_candidates(best, best_logits, best_scores, current, logits, scores, labels)
            if step == int(config.get('score_only_steps', 0)):
                break
            with torch.enable_grad():
                x = current.detach().requires_grad_(True)
                logits, scores = detector(x)
                true = logits.gather(1, labels[:, None]).squeeze(1)
                other = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1)
                loss = F.relu(.1 - (other - true)) + scores / scale
                gradient = torch.autograd.grad(loss.sum(), x)[0]
            if not torch.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite score-refinement gradient')
            step_size = float(config['step_size']) * (.5 if step < config['score_only_steps'] // 2 else .125)
            current = x.detach() - step_size * gradient.sign()
            current = torch.maximum(torch.minimum(current, originals + epsilon), originals - epsilon).clamp(0, 1)
    return best.detach(), best_logits.detach(), best_scores.detach()


def adaptive_evaluation(config, directory, methods, data, device, normal, thresholds):
    images, labels, ids = stack_data(data['evaluation'])
    positions = stratified_take(labels.numpy(), int(config['adaptive'].get('limit', 0)), int(config['dataset']['split_seed']))
    positions = torch.tensor(positions)
    images, labels, ids = images[positions], labels[positions], ids[positions]
    warm_payload = torch.load(directory / 'attacks/pgd_8px.pt', map_location='cpu', weights_only=False)
    warm = warm_payload['images'][positions]
    frozen_hash = sha256_file(directory / 'frozen_detectors.pt')
    rows = []
    for name in config['adaptive']['methods']:
        detector = methods[name]
        if name == 'FS':
            detector.bpda = True
        calibration = thresholds[name]['target_calibration']
        batch = 1 if name == 'DoFA' else int(config['adaptive']['batch_size'])
        results = []
        for start in range(0, len(images), batch):
            end = min(start + batch, len(images))
            path = directory / 'adaptive' / name / f'{start:05d}.pt'
            binding = stable_hash({'ids': ids[start:end].tolist(), 'config': config['adaptive'], 'tau': calibration,
                                   'detectors_sha256': frozen_hash})
            if path.is_file():
                saved = torch.load(path, map_location='cpu', weights_only=False)
                if saved['binding'] != binding:
                    raise ValueError('Adaptive cache binding mismatch')
            else:
                seed_everything(int(config['seed']) + start)
                started = time.perf_counter()
                x, y, w = images[start:end].to(device), labels[start:end].to(device), warm[start:end].to(device)
                generated, logits, scores, events = joint_pgd(detector, x, y, w, calibration,
                                                            config['adaptive'], int(config['seed']) + start)
                generated, logits, scores = refine_low_scores(detector, x, y, generated, calibration, config['adaptive'])
                with torch.no_grad():
                    final_logits, final_scores = detector(generated)
                torch.testing.assert_close(final_logits, logits)
                torch.testing.assert_close(final_scores, scores, atol=1e-5, rtol=1e-4)
                if float((generated-x).abs().max()) > config['adaptive']['epsilon'] + 1e-6 or generated.min() < 0 or generated.max() > 1:
                    raise ValueError('Adaptive witness violates budget')
                saved = {'images': generated.cpu(), 'logits': final_logits.cpu(), 'scores': final_scores.cpu(),
                         'ids': ids[start:end], 'binding': binding, 'seconds': time.perf_counter() - started,
                         'events': events, 'gradient': 'explicit_FS_BPDA' if name == 'FS' else
                         'converged_QP_envelope' if name.startswith('CSRD') else 'full_input_gradient'}
                if isinstance(detector, CSRDAdapter):
                    saved['final_qp_gap_max'] = float(detector.last_gap.max())
                atomic_save(saved, path)
            results.append(saved)
            if start == 0 or (start + batch) % (batch * 25) == 0 or end == len(images):
                print(f'adaptive {name}: {end}/{len(images)}', flush=True)
        logits, scores = torch.cat([r['logits'] for r in results]), torch.cat([r['scores'] for r in results])
        clean = normal[name]['evaluation']
        for protocol in ('source_calibration', 'target_calibration'):
            metrics = paired_metrics(clean['scores'][positions], scores, labels, clean['logits'][positions], logits,
                                     thresholds[name][protocol]['threshold'])
            rows.append({'method': name, 'attack': 'detector_specific_adaptive_PGD_plus_score_refinement',
                         'calibration': protocol, 'seconds': sum(r['seconds'] for r in results), **metrics})
        atomic_save({'logits': logits, 'scores': scores, 'ids': ids, 'positions': positions}, directory / 'scores' / f'adaptive_{name}.pt')
        print(f'adaptive {name}: bypass={metrics["joint_bypass_clean_correct"]}, AUROC={metrics["auroc_all"]}', flush=True)
        save_json(directory / 'adaptive_metrics.json', rows)
        if name == 'FS':
            detector.bpda = False
    return rows


def raw_speckle_images(config, sources, ids, looks, seed):
    """Simulated multiplicative intensity noise in verified amplitude plane.

    These are statistical corruption controls, not actual changed acquisitions.
    """
    from advdetect.datasets.phoenix import read_display_amplitude
    root = resolve_path(config['dataset']['root'])
    manifest = json.loads((root / 'conversion_manifest.json').read_text(encoding='utf-8'))
    records = {r['output']: r for r in manifest['records']}
    low, high = manifest['display_clip_db']
    rng = np.random.default_rng(seed)
    values = []
    for identity in ids:
        png = Path(sources['test'].dataset.samples[int(identity)][0])
        record = records[png.relative_to(root).as_posix()]
        raw = resolve_path(config['dataset']['raw_root']) / record['source']
        amplitude = read_display_amplitude(raw)
        amplitude *= np.sqrt(rng.gamma(looks, 1/looks, amplitude.shape)).astype(np.float32)
        db = 20 * np.log10(np.maximum(amplitude, 1e-12))
        gray = np.rint(np.clip((db-low)/(high-low), 0, 1)*255).astype(np.uint8)
        resized = np.asarray(Image.fromarray(gray).resize((128,128), Image.Resampling.LANCZOS)).copy()
        values.append(torch.from_numpy(resized).float()[None] / 255)
    return torch.stack(values)


def natural_evaluation(config, directory, methods, data, sources, device, thresholds):
    images, labels, ids = stack_data(data['evaluation'])
    cfg = config['natural_changes']
    names = ([f'gaussian_{std*255:g}px' for std in cfg['gaussian_stds']] +
             [f'amplitude_speckle_L{looks}' for looks in cfg['speckle_looks']] +
             [f'translate_{shift}px' for shift in cfg['translations_pixels']] +
             [f'db_gain_{factor:g}' for factor in cfg['gain_factors']] + ['sraw_zero_displacement_resampling'])
    results = []
    for index, name in enumerate(names):
        path = directory / 'scores' / f'normal_change_{name}.pt'
        if path.is_file():
            saved = torch.load(path, map_location='cpu', weights_only=False)
        else:
            seed_everything(int(config['seed']) + 4100 + index)
            if name.startswith('gaussian'):
                std = cfg['gaussian_stds'][index]
                transformed = (images + torch.randn_like(images) * std).clamp(0,1)
            elif name.startswith('amplitude'):
                looks = int(name.split('L')[-1])
                transformed = raw_speckle_images(config, sources, ids, looks, int(config['seed']) + index)
            elif name.startswith('translate'):
                shift = int(name.split('_')[1][:-2])
                transformed = F.pad(images, (shift, 0, shift, 0), mode='replicate')[:, :, :128, :128]
            elif name.startswith('db_gain'):
                factor = float(name.split('_')[-1])
                summary = json.loads((resolve_path(config['dataset']['root']) / 'dataset_summary.json').read_text(encoding='utf-8'))
                low, high = summary['display_clip_db']
                transformed = (images + 20 * np.log10(factor) / (high-low)).clamp(0,1)
            else:
                grid = tps_grid(128,128,torch.zeros(3,3,2))
                transformed = F.grid_sample(images, grid.expand(len(images),-1,-1,-1), align_corners=False)
            saved = {}
            for method_name, detector in methods.items():
                logits, scores = collect(detector, transformed, device, 4 if method_name == 'DoFA' else config['batch_size'])
                saved[method_name] = {'logits': logits, 'scores': scores}
            atomic_save(saved, path)
        for method_name, pair in saved.items():
            for protocol in ('source_calibration', 'target_calibration'):
                row = {'change': name, 'method': method_name, 'calibration': protocol,
                       'fpr_all_normal': float((pair['scores'] > thresholds[method_name][protocol]['threshold']).float().mean()),
                       'classification_accuracy': float(pair['logits'].argmax(1).eq(labels).float().mean()),
                       'interpretation': 'nonmalicious_statistical_or_geometric_proxy_not_actual_reimaging'}
                results.append(row)
        print(f'normal corruption {name}: complete', flush=True)
    save_json(directory / 'natural_change_metrics.json', results)
    return results


def additional_tensor_bytes(detector):
    excluded = {id(v) for v in detector.model.parameters()} | {id(v) for v in detector.model.buffers()}
    seen, tensors = set(), {}
    def visit(value):
        if id(value) in seen or id(value) in excluded:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            tensors[(str(value.device), storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, dict):
            for k, v in value.items():
                if k not in ('model', 'view'):
                    visit(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)
        elif isinstance(value, nn.Module):
            for key, v in vars(value).items():
                if key != 'model':
                    visit(v)
        elif hasattr(value, '__dict__'):
            for k, v in vars(value).items():
                if k not in ('model','view'):
                    visit(v)
    visit(detector)
    return sum(tensors.values())


def cost_evaluation(config, directory, methods, data, device, model):
    images, _, _ = stack_data(data['evaluation'])
    count = min(len(images), int(config['evaluation']['timing_samples']))
    x = images[:count].to(device)
    results = []
    for name, method in [('classifier', model), *methods.items()]:
        with torch.no_grad():
            warm_started=time.perf_counter()
            for _ in range(20):
                method(x[:1])
            sync(device)
            while time.perf_counter()-warm_started < .25:
                method(x[:1]);sync(device)
            times = []
            for _ in range(int(config['evaluation']['timing_repeats'])):
                for image in x:
                    sync(device)
                    started = time.perf_counter()
                    method(image[None])
                    sync(device)
                    times.append((time.perf_counter()-started)*1000)
        result = {'method': name, 'batch_size': 1, 'repetitions': len(times),
                  'mean_ms': float(np.mean(times)), 'median_ms': float(np.median(times)),
                  'p95_ms': float(np.quantile(times,.95)),
                  'extra_persistent_tensor_bytes': 0 if name == 'classifier' else additional_tensor_bytes(method),
                  'device': str(device), 'includes_classifier': True, 'gpu_synchronization': device.type == 'cuda'}
        results.append(result)
        print(f'cost {name}: {result["median_ms"]:.3f} ms/image', flush=True)
    save_json(directory / 'cost_metrics.json', results)
    return results


def ablation_evaluation(config, directory, ablations, data, device):
    images, labels, _ = stack_data(data['evaluation'])
    calibration, _, _ = stack_data(data['target_calibration'])
    rows = []
    for name, detector in ablations.items():
        path = directory / 'scores' / f'ablation_{name}.pt'
        if path.is_file():
            saved = torch.load(path, map_location='cpu', weights_only=False)
        else:
            cl, cs = collect(detector, images, device)
            _, cal_scores = collect(detector, calibration, device)
            tau = calibrate_threshold(cal_scores.numpy(), .05)['threshold']
            saved = {'clean_logits': cl, 'clean_scores': cs, 'threshold': tau, 'attacks': {}}
            for attack in ('pgd_8px','autoattack_8px','sraw'):
                adversarial = torch.load(directory / 'attacks' / f'{attack}.pt', map_location='cpu', weights_only=False)['images']
                al, ads = collect(detector, adversarial, device)
                saved['attacks'][attack] = {'logits': al, 'scores': ads}
            atomic_save(saved, path)
        for attack, pair in saved['attacks'].items():
            rows.append({'method': name, 'attack': attack, **paired_metrics(saved['clean_scores'],pair['scores'],labels,
                         saved['clean_logits'],pair['logits'],saved['threshold'])})
        print(f'ablation {name}: complete', flush=True)
    save_json(directory / 'ablation_metrics.json', rows)
    return rows
