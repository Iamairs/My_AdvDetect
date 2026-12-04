"""Isolated, read-only cache experiment for directional reference weights."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/r018_aspect_reference'))
from layer_evidence import CASES, MODELS, bootstrap, cached_batches, check_data, clean_batches, extract, read, table


def weights_and_cost(bank, query, classes, cfg, solver_type):
    bank = torch.as_tensor(bank, dtype=torch.float64)
    query = torch.as_tensor(query, dtype=torch.float64)
    scale = query.shape[1]
    gram = bank @ bank.transpose(1, 2) / scale + cfg['eta'] * torch.eye(bank.shape[1], dtype=bank.dtype)
    solver = solver_type(gram)
    weights, costs, max_gap = [], [], 0.
    for x, label in zip(query.split(256), torch.from_numpy(classes).split(256), strict=True):
        linear = (bank[label] @ x.unsqueeze(-1)).squeeze(-1) / scale
        value, weight, gap, _ = solver.value(gram[label], linear, x.square().mean(1), label)
        weights.append(weight.numpy())
        costs.append(value.numpy())
        max_gap = max(max_gap, float(gap.max()))
    if max_gap > cfg['gap_limit']:
        raise ValueError(f'Optimality gap exceeds tolerance: {max_gap}')
    return np.concatenate(weights), np.concatenate(costs), max_gap


def cost_at(bank, query, classes, weights, eta):
    parts = []
    for start in range(0, len(query), 256):
        end = start + 256
        weight = weights[start:end]
        fit = np.einsum('nkd,nk->nd', bank[classes[start:end]], weight)
        parts.append(np.square(query[start:end] - fit).mean(1) + eta * np.square(weight).sum(1))
    return np.concatenate(parts)


def build_scores(bank, query, classes, cfg, solver_type, size, dev):
    scores, gaps = {}, {}
    solutions = [weights_and_cost(bank[:, :, i], query[:, i], classes, cfg, solver_type) for i in range(4)]
    for i, (_, _, gap) in enumerate(solutions, 1):
        gaps[f'L{i}'] = gap
    permutations = np.stack([np.random.default_rng(cfg['seed'] + k).permutation(bank.shape[1])
                             for k in range(len(bank))])
    for early, late in cfg['layers']:
        a, b = early - 1, late - 1
        name = f'L{early}{late}'
        wa, ea, _ = solutions[a]
        wb, eb, _ = solutions[b]
        _, shared, gaps[name] = weights_and_cost(
            bank[:, :, [a, b]].reshape(len(bank), bank.shape[1], -1),
            query[:, [a, b]].reshape(len(query), -1), classes, cfg, solver_type)
        excess = cost_at(bank[:, :, b], query[:, b], classes, wa, cfg['eta']) - eb
        reverse = cost_at(bank[:, :, a], query[:, a], classes, wb, cfg['eta']) - ea
        shuffled = cost_at(bank[:, :, b], query[:, b], classes, np.take_along_axis(
            wa, permutations[classes], axis=1), cfg['eta']) - eb
        independent = (ea + eb) / 2
        for delta in (excess, reverse, shuffled, shared-independent):
            if delta.min() < -2 * cfg['gap_limit']:
                raise ValueError(f'Fixed feasible weights unexpectedly improve the optimum: {name}')
        scores.update({f'{name}/deep': eb, f'{name}/shared': shared, f'{name}/independent': independent,
                       f'{name}/excess_only': np.maximum(excess, 0)})

        def robust_scale(values):
            values = np.log(np.maximum(values, 1e-12))
            q25, median, q75 = np.quantile(values[dev], [.25, .5, .75])
            return (values - median) / max(q75 - q25, 1e-8)

        deep_z = robust_scale(eb)
        excess, reverse, shuffled = (robust_scale(np.maximum(x, 0)) for x in (excess, reverse, shuffled))
        for weight in cfg['direction_weights']:
            scores[f'{name}/directional/{weight:g}'] = deep_z + weight * excess
            scores[f'{name}/reverse/{weight:g}'] = deep_z + weight * reverse
            scores[f'{name}/shuffled/{weight:g}'] = deep_z + weight * shuffled
        scores[f'{name}/deep_component'] = eb
        scores[f'{name}/excess_component'] = np.maximum(
            cost_at(bank[:, :, b], query[:, b], classes, wa, cfg['eta']) - eb, 0)
    return {k: v.reshape(5, size) for k, v in scores.items()}, gaps


def auc(clean, attack):
    return float(roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(attack))], np.r_[clean, attack]))


def matched_threshold(normal, rate):
    return float(np.sort(normal)[-1-int(len(normal) * rate)])


def selection(scores, dev, success, rate):
    rows = []
    for name, score in scores.items():
        if '_component' in name:
            continue
        normal = score[0, dev]
        cut = matched_threshold(normal, rate)
        positives = [score[i, dev[mask[dev]]] for i, mask in enumerate(success, 1)]
        rows.append(dict(method=name, dev_tpr=float(np.mean([(x > cut).mean() for x in positives])),
                         dev_auroc=float(np.mean([auc(normal, x) for x in positives]))))
    rows.sort(key=lambda row: (-row['dev_tpr'], -row['dev_auroc'], row['method']))

    def best(predicate):
        return next(row['method'] for row in rows if predicate(row['method']))

    directional = best(lambda x: '/directional/' in x)
    pair, _, weight = directional.split('/')
    chosen = dict(single64=best(lambda x: x.startswith('single64/')),
                  shared64=best(lambda x: x.endswith('/shared')),
                  directional=directional, shared_same_pair=f'{pair}/shared',
                  independent_same_pair=f'{pair}/independent', deep32_same_pair=f'{pair}/deep',
                  excess_only=f'{pair}/excess_only', reverse_same_pair=f'{pair}/reverse/{weight}',
                  shuffled_same_pair=f'{pair}/shuffled/{weight}', shared96='prior/shared96')
    return chosen, rows


def evaluate(model, scores, roles, success, cal, ev, labels, clean_pred, azimuth, aspect_distance,
             scenes, cfg, calibrate):
    metrics, pairs, angles, per_case = [], [], [], {}
    rate = cfg['target_fpr']
    true = clean_pred[ev] == labels[ev]
    width = cfg['azimuth_bin_degrees']
    bounds = [('target_az', lo, lo+width, (azimuth[ev] >= lo) & (azimuth[ev] < lo+width))
              for lo in range(0, 360, width)]
    bounds += [('pred_class_ref_az_gap', lo, hi, (aspect_distance[ev] >= lo) & (aspect_distance[ev] < hi))
               for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 181))]
    per_role = {}
    for role, name in roles.items():
        score = scores[name]
        clean = score[0, ev]
        frozen = calibrate(score[0, cal], rate)['threshold']
        if frozen is None:
            raise ValueError('Normal threshold calibration too small')
        matched = matched_threshold(clean, rate)
        per_role[role] = (frozen, matched)
        for kind, cut in (('frozen', frozen), ('matched', matched)):
            for attribute, lo, hi, mask in bounds:
                for cohort, keep in (('all', mask), ('clean_correct', mask & true)):
                    angles.append(dict(model=model, role=role, method=name, threshold_type=kind,
                                       attribute=attribute, lo=lo, hi=hi, cohort=cohort,
                                       n=int(keep.sum()), fp=int((clean[keep] > cut).sum())))
        for i, (case, mask) in enumerate(zip(CASES, success, strict=True), 1):
            ids = ev[mask[ev]]
            adv = score[i, ids]
            metrics.append(dict(model=model, condition=case, role=role, method=name, n_normal=len(clean),
                                n_success=len(ids), auroc=auc(clean, adv), auroc_all=auc(clean, score[i, ev]),
                                frozen_threshold=frozen, matched_threshold=matched,
                                frozen_fp=int((clean > frozen).sum()), matched_fp=int((clean > matched).sum()),
                                frozen_hit=int((adv > frozen).sum()), matched_hit=int((adv > matched).sum())))
    for i, (case, mask) in enumerate(zip(CASES, success, strict=True), 1):
        ids = ev[mask[ev]]
        for mode, index in (('frozen', 0), ('matched', 1)):
            chosen = scores[roles['directional']]
            tau = per_role['directional'][index]
            adv_flag, clean_flag = chosen[i, ids] > tau, chosen[0, ev] > tau
            for control in roles.keys() - {'directional'}:
                base = scores[roles[control]]
                base_tau = per_role[control][index]
                base_adv, base_clean = base[i, ids] > base_tau, base[0, ev] > base_tau
                delta = adv_flag.astype(float) - base_adv
                lo, hi = bootstrap(delta, scenes[ids], cfg['bootstrap_repeats'], cfg['seed'])
                gain, loss = adv_flag & ~base_adv, base_adv & ~adv_flag
                new_fp, fixed_fp = clean_flag & ~base_clean, base_clean & ~clean_flag
                pairs.append(dict(model=model, condition=case, threshold_type=mode, baseline=control, n=len(ids),
                                  gained=int(gain.sum()), lost=int(loss.sum()), delta=delta.mean(),
                                  ci_low=lo, ci_high=hi, new_fp=int(new_fp.sum()), fixed_fp=int(fixed_fp.sum())))
                for label, affected in (('new_hits', ids[gain]), ('lost_hits', ids[loss]),
                                        ('new_false_positives', ev[new_fp]), ('fixed_false_positives', ev[fixed_fp])):
                    per_case[f'{case}__{mode}__{control}__{label}'] = affected
    return metrics, pairs, angles, per_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_directional_reference.yaml')
    cfg = yaml.safe_load((ROOT / parser.parse_args().config).read_text(encoding='utf-8'))
    cfg = {**yaml.safe_load((ROOT / cfg['base_config']).read_text(encoding='utf-8')), **cfg}
    snapshot, prior = ROOT / cfg['source_snapshot'], ROOT / cfg['prior_run']
    if subprocess.check_output(['git', '-C', str(snapshot), 'rev-parse', 'HEAD'], text=True).strip() != cfg['source_commit']:
        raise ValueError('Project snapshot differs from configuration')
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.datasets.phoenix import read_header
    from advdetect.evaluation.metrics import calibrate_threshold
    from advdetect.models.mstar import MstarClassifier
    from advdetect.optimization.simplex import FixedSimplexQP
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform
    from research.r015_sar_benchmark.comparison import FeatureView

    out = create_run({**cfg, 'output_root': str(ROOT / cfg['output_root'])}, 'mstar-directional-reference')
    print(f'RUN_DIR={out}', flush=True)
    try:
        base, cache, weights = (ROOT / cfg[name] for name in ('dataset', 'cache', 'weights'))
        previous = read(prior / 'verification.json')
        binding = read(cache / 'inputs.json')
        manifest_path = base / 'conversion_manifest.json'
        if not sha256_file(manifest_path) == binding['conversion_manifest_sha256'] == previous['data_sha256']:
            raise ValueError('Conversion manifest differs')
        manifest = read(manifest_path)
        datasets = {s: MstarImages(base / s) for s in ('train', 'test')}
        records = check_data(datasets, base, manifest, binding, sha256_file)
        labels = np.array(datasets['test'].targets)
        train_labels = np.array(datasets['train'].targets)
        scenes = np.array([r['parent_scene'] for r in records['test']])
        angles = {}
        for split, rows in records.items():
            values = []
            for row in rows:
                raw = Path(manifest['raw_root']) / row['source']
                if sha256_file(raw) != row['source_sha256']:
                    raise ValueError(f'Underlying SAR chip differs: {raw}')
                header, *_ = read_header(raw)
                if header['ParentScene'] != row['parent_scene']:
                    raise ValueError(f'Scene differs: {raw}')
                values.append(float(header['TargetAz']) % 360)
            angles[split] = np.asarray(values)
        if not all(np.isfinite(x).all() for x in angles.values()):
            raise ValueError('A non-finite azimuth was found')
        split = read(prior / 'split.json')
        available, evaluation = np.array(split['calibration']), np.array(split['evaluation'])
        d, c = next(StratifiedGroupKFold(2, shuffle=True, random_state=cfg['seed']).split(
            available, labels[available], scenes[available]))
        dev, cal = available[d], available[c]
        split_ids = dict(development=dev.tolist(), calibration=cal.tolist(), evaluation=evaluation.tolist())
        scene_sets = [set(scenes[x]) for x in (dev, cal, evaluation)]
        if any(scene_sets[i] & scene_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError('Scene overlap in study split')
        save_json(out / 'split.json', split_ids)
        feature_cfg = yaml.safe_load((snapshot / 'configs/experiments/studies/sar_benchmark/'
                                     'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
        torch.set_num_threads(4)
        device = torch.device(cfg['device'])
        metric_rows, pair_rows, angle_rows, selections, audit = [], [], [], [], {}
        for name in MODELS:
            old = previous['models'][name]
            path = weights / Path(read(cache / name / CASES[0] / 'manifest.json')['checkpoint']).name
            digest = sha256_file(path)
            if not digest == binding['checkpoint_sha256'][name] == old['checkpoint_sha256']:
                raise ValueError(f'Checkpoint differs: {name}')
            payload = torch.load(path, map_location='cpu', weights_only=True)
            validate_classifier_dataset(payload, base)
            view = FeatureView(MstarClassifier(payload).to(device).eval(), feature_cfg[name])
            _, train = extract(view, clean_batches(datasets['train'], cfg['batch_size']), device)
            clean_pred, clean = extract(view, clean_batches(datasets['test'], cfg['batch_size']), device)
            views, preds = [clean], [clean_pred]
            with np.load(prior / f'{name}_evidence.npz', allow_pickle=False) as old_data:
                for case in CASES:
                    cached = cache / name / case / 'adv_images.npy'
                    if sha256_file(cached) != old['cached_cases'][case]['images_sha256']:
                        raise ValueError(f'Cache differs: {name}/{case}')
                    images = np.load(cached, mmap_mode='r', allow_pickle=False)
                    if images.shape != (len(labels), 1, 128, 128) or images.dtype != np.float32:
                        raise ValueError(f'Unexpected cached image format: {name}/{case}')
                    pred, features = extract(view, cached_batches(images, cfg['batch_size']), device)
                    preds.append(pred)
                    views.append(features)
                    if not np.array_equal(pred, old_data[f'{case}__prediction']):
                        raise ValueError(f'Prediction replay differs: {name}/{case}')
                if not np.array_equal(clean_pred, old_data['test__prediction']):
                    raise ValueError(f'Clean prediction replay differs: {name}')
                with threadpool_limits(limits=2):
                    transforms = [fit_transform(x, cfg['wide_pca_dim']) for x in train[:4]]
                    width = cfg['pca_dim']
                    fit = np.stack([transform(x, t).numpy()[:, :width] for x, t in zip(train[:4], transforms, strict=True)], axis=1)
                    query = np.concatenate([np.stack([transform(x, t).numpy()[:, :width]
                        for x, t in zip(features[:4], transforms, strict=True)], axis=1) for features in views])
                    bank_ids = []
                    for label in np.unique(train_labels):
                        ids = np.flatnonzero(train_labels == label)
                        packed = torch.from_numpy(fit[ids, 1:].reshape(len(ids), -1))
                        bank_ids.append(ids[choose_medoids(packed, cfg['reference_count'], cfg['seed']+int(label)).numpy()])
                    bank_ids = np.stack(bank_ids)
                    scores, gaps = build_scores(fit[bank_ids], query, np.concatenate(preds), cfg, FixedSimplexQP, len(labels), dev)
                for layer in ('L1', 'L2', 'L3', 'L4', 'head'):
                    key = f'{layer}_own{2*width}'
                    if f'test__{key}' in old_data:
                        scores[f'single64/{layer}'] = np.stack([old_data[f'{case}__{key}'] for case in ('test', *CASES)])
                scores['prior/shared96'] = np.stack([old_data[f'{case}__L234_shared'] for case in ('test', *CASES)])
                if not np.allclose(scores['L24/shared'], np.stack([
                    old_data[f'{case}__L24_shared'] for case in ('test', *CASES)]), atol=1e-6, rtol=0):
                    raise ValueError('Existing pair CSRD did not reproduce')
            del view
            success = (np.stack(preds[1:]) != labels[None]) & (clean_pred == labels)[None]
            picked, ranking = selection(scores, dev, success, cfg['target_fpr'])
            for row in ranking:
                selections.append(dict(model=name, **row))
            distance = np.abs((angles['test'][:, None]-angles['train'][bank_ids[clean_pred]]+180) % 360 - 180).min(1)
            m, p, a, examples = evaluate(name, scores, picked, success, cal, evaluation, labels, clean_pred,
                                          angles['test'], distance, scenes, cfg, calibrate_threshold)
            metric_rows.extend(m)
            pair_rows.extend(sorted(p, key=lambda r: (r['condition'], r['threshold_type'], r['baseline'])))
            angle_rows.extend(a)
            audit[name] = dict(checkpoint_sha256=digest, roles=picked, max_gap=max(gaps.values()),
                               n_train=len(train_labels), n_test=len(labels), checked_existing_pair='L24/shared')
            np.savez_compressed(out / f'{name}.npz', predictions=np.stack(preds), labels=labels, scenes=scenes,
                                reference_ids=bank_ids, test_azimuth=angles['test'], reference_azimuth_gap=distance,
                                **scores, **examples)
            table(out / 'metrics.csv', metric_rows)
            table(out / 'paired.csv', pair_rows)
            table(out / 'azimuth.csv', angle_rows)
            table(out / 'development_selection.csv', selections)
            save_json(out / 'verification.json', audit)
            print(f'{name}: {picked}', flush=True)
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')


if __name__ == '__main__':
    main()
