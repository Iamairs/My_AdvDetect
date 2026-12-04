"""Read-only evaluation of cached images and feature-layer detector ablations."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader
import yaml


ROOT = Path(__file__).resolve().parents[2]
CASES = ('pgd_4_255', 'pgd_8_255', 'autoattack_4_255', 'autoattack_8_255')
MODELS = ('resnet18', 'mobilenet_v1', 'vit_tiny_patch16')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def extract(view, batches, device):
    scores, features = [], []
    for images in batches:
        logits, values = view.capture(images.to(device), view.stages, head=True)
        pooled = [view.stage_map(values[name]).mean((2, 3)).cpu() for name in view.stages]
        scores.append(logits.argmax(1).cpu())
        features.append([*pooled, values['head'].flatten(1).cpu()])
    return torch.cat(scores).numpy(), [torch.cat(part) for part in zip(*features, strict=True)]


def clean_batches(dataset, batch):
    return (images for images, _, _ in DataLoader(dataset, batch_size=batch))


def cached_batches(images, batch):
    for lo in range(0, len(images), batch):
        yield torch.from_numpy(np.array(images[lo:lo + batch], copy=True))


def check_data(datasets, base, manifest, binding, sha):
    rows = {row['output']: row for row in manifest['records']}
    result = {}
    for split, dataset in datasets.items():
        records = []
        for path, label in dataset.dataset.samples:
            path = Path(path)
            item = rows[path.relative_to(base).as_posix()]
            if sha(path) != item['png_sha256'] or item['model_split'] != split or item['class'] != dataset.classes[label]:
                raise ValueError(f'Data identity differs at {path}')
            records.append(item)
        if dataset.classes != binding['class_names']:
            raise ValueError(f'Class order differs for {split}')
        result[split] = records
    for index, (row, cached) in enumerate(zip(result['test'], binding['samples'], strict=True)):
        if (index, row['output'], row['png_sha256'], datasets['test'].targets[index]) != (
            cached['id'], cached['path'], cached['png_sha256'], cached['label']
        ):
            raise ValueError(f'Cached test ID {index} differs')
    return result


def distances(fit, bank_classes, feature, classes, neighbors, metric):
    values = np.empty(len(feature), dtype=float)
    for label in np.unique(classes):
        mask = classes == label
        bank = fit[bank_classes == label]
        q = feature[mask]
        if metric == 'cosine':
            bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-12)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            pairwise = np.clip(1 - q @ bank.T, 0, 2)
        else:
            pairwise = (np.sum(q*q, axis=1)[:, None] + np.sum(bank*bank, axis=1) - 2*q @ bank.T) / q.shape[1]
            pairwise = np.maximum(pairwise, 0)
        values[mask] = np.partition(pairwise, neighbors - 1, axis=1)[:, :neighbors].mean(1)
    return values


def normal_scales(cal_distance, cal_labels, scores, classes):
    ranks, log_ratios = np.empty(len(scores), dtype=float), np.empty(len(scores), dtype=float)
    for label in np.unique(classes):
        dist = np.sort(cal_distance[cal_labels == label])
        if len(dist) < 10:
            raise ValueError(f'Insufficient normal calibration support for class {label}: {len(dist)}')
        mask = classes == label
        ranks[mask] = np.searchsorted(dist, scores[mask], side='right') / len(dist)
        ratio = scores[mask] / max(float(np.quantile(dist, .95)), 1e-12)
        log_ratios[mask] = np.log(np.maximum(ratio, 1e-12))
    return ranks, log_ratios


def bootstrap(values, groups, repeats, seed):
    _, ids = np.unique(groups, return_inverse=True)
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=values)
    draw = np.random.default_rng(seed).integers(len(counts), size=(repeats, len(counts)))
    resampled = sums[draw].sum(1) / counts[draw].sum(1)
    return np.quantile(resampled, [.025, .975])


def geometry(model, raw, transformed, predictions, labels, cal, evaluation, scenes, cfg, output_rows):
    eligible_cal = cal[predictions['test'][cal] == labels['test'][cal]]
    ranks = {}
    for metric, representation in (('pca_l2', transformed), ('raw_cosine', raw)):
        normal = labels['test'][eligible_cal]
        source_views = [np.asarray(z) for z in representation['train']]
        normal_distances = [distances(source, labels['train'], np.asarray(test)[eligible_cal], normal,
                                      cfg['neighbors'], metric)
                            for source, test in zip(source_views, representation['test'], strict=True)]
        for case in (*CASES, 'natural_misclassified', 'natural_correct'):
            target = case if case in CASES else 'test'
            natural_correct = predictions['test'][evaluation] == labels['test'][evaluation]
            mask = {
                'natural_misclassified': ~natural_correct, 'natural_correct': natural_correct,
            }.get(case, natural_correct & (predictions[target][evaluation] != labels['test'][evaluation]))
            keep = evaluation[mask]
            wrong = predictions[target][keep]
            by_stage, before = [], []
            for i, source in enumerate(source_views):
                test = np.asarray(representation['test'][i])
                adv = np.asarray(representation[target][i])
                da = distances(source, labels['train'], adv[keep], wrong, cfg['neighbors'], metric)
                db = distances(source, labels['train'], test[keep], wrong, cfg['neighbors'], metric)
                by_stage.append(normal_scales(normal_distances[i], normal, da, wrong))
                before.append(normal_scales(normal_distances[i], normal, db, wrong))
            for index, metric_name in enumerate((metric, f'{metric}_log_ratio95')):
                after, clean = (np.stack([values[index] for values in matrix], axis=1) for matrix in (by_stage, before))
                delta = after[:, 3] - after[:, 0]
                low, high = bootstrap(delta, scenes[keep], cfg['bootstrap_repeats'], cfg['seed'])
                row = dict(model=model, condition=case, metric=metric_name, n=len(keep),
                           strict_decrease=float((np.diff(after[:, :4], axis=1) < 0).all(1).mean()),
                           nonincrease_with_drop=float(((np.diff(after[:, :4], axis=1) <= 0).all(1) & (delta < 0)).mean()),
                           stage4_closer=float((delta < 0).mean()), stage4_farther=float((delta > 0).mean()),
                           mean_change=float(delta.mean()), low=float(low), high=float(high))
                for i, name in enumerate(('stage1', 'stage2', 'stage3', 'stage4', 'head')):
                    row.update({name: float(np.median(after[:, i])), f'{name}_clean_wrong_class': float(np.median(clean[:, i])),
                                f'{name}_moved_toward_wrong_class': float((after[:, i] < clean[:, i]).mean())})
                output_rows.append(row)
                ranks[metric_name, case] = keep, after, clean
    return ranks


def qp_score(banks, query, classes, cfg, solver_type):
    bank = torch.as_tensor(banks, dtype=torch.float64).flatten(2)
    q = torch.as_tensor(query, dtype=torch.float64).flatten(1)
    width = q.shape[1]
    gram = (bank @ bank.transpose(1, 2)) / width + cfg['eta'] * torch.eye(bank.shape[1], dtype=bank.dtype)
    solver = solver_type(gram)
    parts, max_gap = [], 0.
    for batch, label in zip(q.split(512), torch.from_numpy(classes).split(512), strict=True):
        linear = (bank[label] @ batch.unsqueeze(-1)).squeeze(-1) / width
        score, _, gap, _ = solver.value(gram[label], linear, batch.square().mean(1), label)
        parts.append(score.numpy())
        max_gap = max(max_gap, float(gap.max()))
    if max_gap > cfg['gap_limit']:
        raise ValueError(f'Optimization gap {max_gap} exceeds tolerance')
    return np.concatenate(parts), max_gap


def detectors(embedded, wide, predictions, train_labels, cfg, choose, solver_type):
    order = ('val', 'test', *CASES)
    query = np.concatenate([np.stack(embedded[name][:4], axis=1) for name in order])
    train = np.stack(embedded['train'][:4], axis=1)
    classes = np.concatenate([predictions[name] for name in order])

    def pick_ids(packed):
        packed = torch.from_numpy(packed).float()
        chosen = []
        for label in np.unique(train_labels):
            hits = np.flatnonzero(train_labels == label)
            chosen.append(hits[choose(packed[hits], cfg['reference_count'], cfg['seed'] + int(label)).numpy()])
        return np.stack(chosen)

    def pick(stages):
        return train[pick_ids(train[:, stages].reshape(len(train), -1))]

    common = pick([1, 2, 3])
    scores, gaps = {}, {}

    def packed_solve(name, bank, features):
        scores[name], gaps[name] = qp_score(bank, features, classes, cfg, solver_type)

    def solve(name, bank, stages, width=None):
        packed_solve(name, bank[:, :, stages, :width], query[:, stages, :width])

    for i in range(4):
        solve(f'L{i+1}', common, [i])
        solve(f'L{i+1}_own', pick([i]), [i])
    for name, stages in [('L24', [1, 3]), ('L234', [1, 2, 3])]:
        independent = np.mean([scores[f'L{i+1}'] for i in stages], axis=0)
        scores[f'{name}_independent'] = independent
        solve(f'{name}_shared', common, stages)
        gap = scores[f'{name}_shared'] - independent
        if gap.min() < -2 * cfg['gap_limit']:
            raise ValueError('Sharing references unexpectedly reduced the optimized cost')
        scores[f'{name}_sharing_extra'] = np.maximum(gap, 0)
    solve('L24_shared_total32', common, [1, 3], cfg['pca_dim'] // 2)
    # Keep the same number of total coordinates and the equal-layer averaging.
    fixed_width = cfg['pca_dim']
    widths = [(fixed_width + 1)//3, fixed_width - 2*((fixed_width + 1)//3), (fixed_width + 1)//3]
    def pack_equal_layers(features):
        return np.concatenate([features[..., index, :width] * np.sqrt(fixed_width/(3*width))
                               for index, width in zip([1, 2, 3], widths, strict=True)], axis=-1)
    packed_solve('L234_shared_total32', pack_equal_layers(common), pack_equal_layers(query))

    width = cfg['wide_pca_dim']
    for i, label in enumerate(('L1','L2','L3','L4','head')):
        for dimension in ((fixed_width, fixed_width*2, width) if label == 'head' else (fixed_width*2, width)):
            fit = wide['train'][i][:, :dimension]
            if fit.shape[1] != dimension:
                continue
            packed = np.concatenate([wide[split][i][:, :dimension] for split in order])
            method = f'{label}_own' if dimension == fixed_width else f'{label}_own{dimension}'
            packed_solve(method, fit[pick_ids(fit)], packed)

    rng = np.random.default_rng(cfg['seed'])
    shuffled = common.copy()
    for row in shuffled:
        row[:, 1] = row[rng.permutation(len(row)), 1]
    solve('L24_shuffled', shuffled, [1, 3])
    offsets = np.cumsum([0, *(len(predictions[name]) for name in order)])
    separated = {name: {method: values[lo:hi] for method, values in scores.items()}
                 for name, lo, hi in zip(order, offsets[:-1], offsets[1:], strict=True)}
    return separated, gaps


def measure(model, scores, predictions, truth, cal, evaluation, scenes, cfg, threshold, metrics, pairs, ranks):
    fpr = cfg['target_fpr']
    clean = scores['test']
    cutoffs = {k: float(np.sort(v[evaluation])[-1-int(fpr*len(evaluation))]) for k, v in clean.items()}
    for case in CASES:
        keep, ranks_after, _ = ranks['pca_l2', case]
        for method, normal in clean.items():
            raw = scores[case][method]
            tau = threshold(normal[cal], fpr)['threshold']
            tau17 = threshold(scores['val'][method], fpr)['threshold']
            match = cutoffs[method]
            paired_counts = [(normal[evaluation] > bound).sum() for bound in (tau, match, tau17)]
            def auc(positive):
                all_scores = np.r_[normal[evaluation], positive]
                return roc_auc_score(np.arange(len(all_scores)) >= len(evaluation), all_scores)
            metrics.append(dict(model=model, condition=case, method=method, n_normal=len(evaluation), n_success=len(keep),
                                auroc=auc(raw[keep]), auroc_all=auc(raw[evaluation]), threshold=tau,
                                false_positives=int(paired_counts[0]), matched_false_positives=int(paired_counts[1]),
                                false_positives_17=int(paired_counts[2]), hits=int((raw[keep] > tau).sum()),
                                matched_hits=int((raw[keep] > match).sum()), hits_17=int((raw[keep] > tau17).sum())))
        for base, candidate in [('L4','L24_independent'), ('L4_own','L24_shared'), ('L4_own','L24_shared_total32'),
                                ('L24_independent','L24_shared'), ('L24_shuffled','L24_shared'),
                                ('L234_independent','L234_shared')]:
            a = scores[case][base][keep] > cutoffs[base]
            b = scores[case][candidate][keep] > cutoffs[candidate]
            delta = b.astype(float)-a
            low, high = bootstrap(delta, scenes[keep], cfg['bootstrap_repeats'], cfg['seed'])
            gained, lost = b & ~a, a & ~b
            pairs.append(dict(model=model, condition=case, baseline=base, candidate=candidate, n=len(keep),
                              gained=int(gained.sum()), lost=int(lost.sum()), delta=float(delta.mean()),
                              low=float(low), high=float(high),
                              gain_stage2_rank=float(np.median(ranks_after[gained, 1])) if gained.any() else None,
                              gain_stage4_rank=float(np.median(ranks_after[gained, 3])) if gained.any() else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_layer_evidence.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    snapshot = ROOT / cfg['source_snapshot']
    import subprocess
    code = subprocess.check_output(['git', '-C', str(snapshot), 'rev-parse', 'HEAD'], text=True).strip()
    if code != cfg['source_commit']:
        raise ValueError('Latest source snapshot differs from the experiment configuration')
    sys.path[:0] = [str(snapshot), str(snapshot/'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.evaluation.metrics import calibrate_threshold
    from advdetect.models.mstar import MstarClassifier
    from advdetect.optimization.simplex import FixedSimplexQP
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform
    from research.r015_sar_benchmark.comparison import FeatureView

    # create_run normally resolves paths against the source checkout.
    out = create_run({**cfg, 'output_root': str(ROOT/cfg['output_root'])}, 'mstar-layer-evidence')
    print(f'RUN_DIR={out}', flush=True)
    try:
        base, cache, weights = (ROOT/cfg[name] for name in ('dataset','cache','weights'))
        inputs = read(cache/'inputs.json')
        manifest = base/'conversion_manifest.json'
        digest = sha256_file(manifest)
        if inputs['conversion_manifest_sha256'] != digest or read(cache/'verification.json')['status'] != 'passed':
            raise ValueError('Cached data or upstream verification differs')
        datasets = {s: MstarImages(base/s) for s in ('train', 'val', 'test')}
        rows = check_data(datasets, base, read(manifest), inputs, sha256_file)
        labels = {s: np.asarray(ds.targets) for s, ds in datasets.items()}
        scenes = np.asarray([row['parent_scene'] for row in rows['test']])
        splitter = StratifiedGroupKFold(cfg['calibration_folds'], shuffle=True, random_state=cfg['seed'])
        evaluation, cal = next(splitter.split(scenes, labels['test'], scenes))
        if set(scenes[cal]) & set(scenes[evaluation]):
            raise ValueError('Normal calibration and evaluation share scenes')
        save_json(out/'split.json', dict(calibration=cal.tolist(), evaluation=evaluation.tolist(),
                                        cal_scenes=len(set(scenes[cal])), eval_scenes=len(set(scenes[evaluation]))))
        config = yaml.safe_load((snapshot/'configs/experiments/studies/sar_benchmark/mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))
        device = torch.device(cfg['device'])
        torch.set_num_threads(4)
        geometry_rows, detection_rows, paired_rows, checks = [], [], [], {}
        summary = {(r['model'], Path(r['directory']).name): r for r in read(cache/'summary.json')}
        for name in MODELS:
            model_entry = summary[name, CASES[0]]
            model_path = weights / Path(model_entry['checkpoint']).name
            weight_hash = sha256_file(model_path)
            if weight_hash != inputs['checkpoint_sha256'][name] or weight_hash != model_entry['checkpoint_sha256']:
                raise ValueError(f'Classifier identity mismatch: {name}')
            payload = torch.load(model_path, map_location='cpu', weights_only=True)
            validate_classifier_dataset(payload, base)
            model = MstarClassifier(payload).to(device).eval()
            view = FeatureView(model, config['features'][name])
            pred, raw, embedded = {}, {}, {}
            audit = {'checkpoint_sha256': weight_hash, 'cached_cases': {}}
            for split, ds in datasets.items():
                pred[split], raw[split] = extract(view, clean_batches(ds, cfg['batch_size']), device)
            for case in CASES:
                parent = cache/name/case
                case_manifest = read(parent/'manifest.json')
                if case_manifest['checkpoint_sha256'] != weight_hash or case_manifest != summary[name, case]:
                    raise ValueError(f'Cached manifest differs: {name}/{case}')
                for file, key in [('adv_images.npy', 'adv_sha256'), ('scores.npz', 'scores_sha256')]:
                    if sha256_file(parent/file) != case_manifest[key]:
                        raise ValueError(f'Cached bytes differ: {name}/{case}/{file}')
                images = np.load(parent/'adv_images.npy', mmap_mode='r', allow_pickle=False)
                if images.shape != (len(labels['test']), 1, 128, 128) or images.dtype != np.float32:
                    raise ValueError(f'Unexpected cached array: {name}/{case}')
                pred[case], raw[case] = extract(view, cached_batches(images, cfg['batch_size']), device)
                with np.load(parent/'scores.npz', allow_pickle=False) as cached:
                    if not np.array_equal(cached['labels'], labels['test']) or not np.array_equal(cached['sample_ids'], np.arange(len(images))):
                        raise ValueError(f'Metadata in scores differs: {name}/{case}')
                    changed_clean = pred['test'] != cached['clean_predictions']
                    changed_adv = pred[case] != cached['adv_predictions']
                    audit['cached_cases'][case] = dict(n=len(images), clean_mismatches=int(changed_clean.sum()),
                                                     cached_mismatches=int(changed_adv.sum()), images_sha256=case_manifest['adv_sha256'])
                    if max(changed_clean.mean(), changed_adv.mean()) > .01:
                        raise ValueError(f'Prediction replay differs by more than 1%: {name}/{case}')
                print(f'{name}/{case}: feature capture complete', flush=True)
            del view, model
            with threadpool_limits(limits=2):
                transforms = [fit_transform(z, cfg['wide_pca_dim']) for z in raw['train']]
                wide = {split: [transform(z, stats).numpy() for z, stats in zip(values, transforms, strict=True)]
                        for split, values in raw.items()}
                embedded = {split: [z[:, :cfg['pca_dim']] for z in values] for split, values in wide.items()}
                ranks = geometry(name, raw, embedded, pred, labels, cal, evaluation, scenes, cfg, geometry_rows)
                scores, audit['max_qp_gap'] = detectors(embedded, wide, pred, labels['train'], cfg, choose_medoids, FixedSimplexQP)
                measure(name, scores, pred, labels['test'], cal, evaluation, scenes, cfg, calibrate_threshold,
                        detection_rows, paired_rows, ranks)
            payload = {'test_id': np.arange(len(scenes)), 'label': labels['test'], 'scene': scenes}
            for split in ('val','test',*CASES):
                payload[f'{split}__prediction'] = pred[split]
                payload.update({f'{split}__{method}': values for method, values in scores[split].items()})
            for (metric, case), (ids, a, b) in ranks.items():
                payload.update({f'{metric}__{case}__ids': ids, f'{metric}__{case}__ranks': a, f'{metric}__{case}__clean': b})
            np.savez_compressed(out/f'{name}_evidence.npz', **payload)
            checks[name] = audit
            table(out/'geometry.csv', geometry_rows)
            table(out/'detection.csv', detection_rows)
            table(out/'paired.csv', paired_rows)
            save_json(out/'verification.json', dict(source_commit=code, data_sha256=digest, models=checks))
            print(f'{name}: measurement complete', flush=True)
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')


if __name__ == '__main__':
    main()
