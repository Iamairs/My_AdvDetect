"""Compare six detectors on the frozen CIFAR-100 models and test caches."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from osqp import OSQPException
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from advdetect.datasets.cifar import build_data, stratified_partition
from advdetect.detectors.baselines.sar import FeatureSqueezingDetector, LIDDetector, MahalanobisDetector, fit_linear, linear_score
from advdetect.evaluation.metrics import calibrate_threshold, detection_metrics
from advdetect.models import load_classifier
from advdetect.optimization.simplex import FixedSimplexQP
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform
from research.r015_sar_benchmark.comparison import FeatureView, collect, fit_lr, lid_vectors, md_vectors
from research.r015_sar_benchmark.dofa import DoFADetector
from research.r020_csrd_configuration.fast_qp import CertifiedSimplexQP
from scripts.studies.sar_benchmark.evaluate_detectors import make_fit_pairs


DEFAULT = 'configs/experiments/studies/cifar100/evaluate_detectors.yaml'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def labels(subset):
    return torch.as_tensor(np.asarray(subset.source.targets)[subset.indices], dtype=torch.long)


def native_images(subset, positions):
    ids = np.asarray(subset.indices)[positions]
    return torch.as_tensor(subset.source.data[ids]).permute(0, 3, 1, 2).contiguous().float().div_(255)


def draw(targets, count, seed):
    chosen, remaining = stratified_partition(np.asarray(targets), count, seed)
    return np.asarray(chosen), np.asarray(remaining)


def cka(a, b):
    a, b = a.double() - a.double().mean(0), b.double() - b.double().mean(0)
    denominator = (a.T @ a).norm() * (b.T @ b).norm()
    return float(((a.T @ b).norm().square() / denominator.clamp_min(1e-20)).clamp(0, 1))


class SpatialCSRD:
    def __init__(self, view, images, y, blocks, config, seed, device, batch):
        self.view, self.config = view, config
        probe, _ = draw(y, config['cka_fit_size'], seed)
        pooled = [[] for _ in blocks]
        with torch.no_grad():
            for x in images[probe].split(batch):
                _, maps = view.capture(x.to(device), blocks)
                for name, parts in zip(blocks, pooled, strict=True):
                    parts.append(maps[name].mean((2, 3)).cpu())
        bases = [torch.cat(parts) for parts in pooled]
        projected = [transform(x, fit_transform(x, config['cka_pca_dimensions'])) for x in bases]
        travel = np.r_[0., np.cumsum([1 - cka(a, b) for a, b in zip(projected[:-1], projected[1:], strict=True)])]
        early_width, mid_width, late_width = config['global_dimensions']
        early = next(i for i, x in enumerate(bases) if x.shape[1] >= early_width)
        late = max(i for i, x in enumerate(bases) if x.shape[1] >= late_width)
        middle_candidates = [i for i in range(early + 1, late) if bases[i].shape[1] >= mid_width]
        if travel[late] - travel[early] <= 1e-12:
            middle = min(middle_candidates, key=lambda i: abs(i - (early + late) / 2))
        else:
            middle = min(middle_candidates, key=lambda i: abs(travel[i] - (travel[early] + travel[late]) / 2))
        self.layers = [blocks[i] for i in (early, middle, late)]
        pieces = [self.features(x.to(device)) for x in images.split(batch)]
        tensors = [torch.cat(parts) for parts in zip(*pieces, strict=True)]
        dims = [*config['global_dimensions'], config['spatial_dimensions']]
        self.transforms = [fit_transform(x, width) for x, width in zip(tensors, dims, strict=True)]
        points = self.embed(tensors)
        if points.shape[1] != sum(dims):
            raise ValueError('CSRD features did not support the configured projection dimensions')
        refs = []
        for label in sorted(y.unique().tolist()):
            candidates = torch.where(y == label)[0]
            refs.append(candidates[choose_medoids(points[candidates], config['references_per_class'], seed + label)])
        self.ids = torch.stack(refs)
        self.bank = points[self.ids]
        self.gram = self.bank @ self.bank.transpose(1, 2) / points.shape[1]
        self.gram += config['eta'] * torch.eye(self.gram.shape[-1], dtype=self.gram.dtype)
        self.solver = FixedSimplexQP(self.gram)
        self.fallback = CertifiedSimplexQP(self.gram)
        self.audit = {'layers': self.layers, 'cka_travel': travel.tolist(), 'max_qp_gap': 0.0,
                      'qp_fallback_batches': 0, 'qp_fallback_rows': 0}

    @torch.no_grad()
    def features(self, x, maps=None):
        if maps is None:
            _, maps = self.view.capture(x, self.layers)
        selected = [maps[key] for key in self.layers]
        grid = F.adaptive_avg_pool2d(selected[0], self.config['spatial_grid']).flatten(2)
        grid = (grid - grid.mean(2, keepdim=True)).flatten(1)
        return [part.mean((2, 3)).cpu() for part in selected] + [grid.cpu()]

    def embed(self, tensors):
        return torch.cat([transform(x, p) for x, p in zip(tensors, self.transforms, strict=True)], 1).double()

    def score(self, x, prediction, maps):
        points = self.embed(self.features(x, maps))
        refs = self.bank[prediction]
        linear = (refs @ points.unsqueeze(2)).squeeze(2) / points.shape[1]
        gram, constant = self.gram[prediction], points.square().mean(1)
        try:
            score, _, gap, _ = self.solver.value(gram, linear, constant, prediction)
            solved = torch.isfinite(score).all() and torch.isfinite(gap).all() and float(gap.max()) <= self.config['gap_tolerance']
        except OSQPException:
            solved = False
        if not solved:
            score, _, gap, _ = self.fallback.value(gram, linear, constant, prediction)
            self.audit['qp_fallback_batches'] += 1
            self.audit['qp_fallback_rows'] += len(prediction)
        self.audit['max_qp_gap'] = max(self.audit['max_qp_gap'], float(gap.max()))
        if self.audit['max_qp_gap'] > self.config['gap_tolerance']:
            raise RuntimeError(f'Uncertified CSRD QP score: {self.audit}')
        return score.numpy()


def fit_detectors(config, view, clean, dev, y, dev_y, split_ids, directory, device, partial):
    settings, seed = config['evaluation'], config['seed']
    batch = settings['batch_size']
    ref_images, ref_labels = clean['reference'], y[split_ids['reference']]
    reference_parts = []
    with torch.no_grad():
        for x in ref_images.split(batch):
            _, maps = view.forward_with_stages(x.to(device))
            reference_parts.append([a.mean((2, 3)).cpu() for a in maps])
    features = [torch.cat(parts) for parts in zip(*reference_parts, strict=True)]
    md = MahalanobisDetector(view, **config['md'])
    md.fit_features([features[s - 1] for s in md.stages], ref_labels, config['model']['num_classes'])
    md.scales = torch.cat([md_vectors([x[i:i + batch] for x in features], md, device)
                            for i in range(0, len(ref_labels), batch)]).mean(0).clamp_min(1e-6)
    lid = LIDDetector(view, config['lid']['stages'], config['lid']['neighbors'])
    refs = torch.randperm(len(ref_labels), generator=torch.Generator().manual_seed(seed))[:config['lid']['reference_count']]
    lid.references = [features[stage - 1][refs].to(device) for stage in lid.stages]
    csrd = SpatialCSRD(view, ref_images, ref_labels, config['features'][directory.name]['blocks'],
                       config['csrd'], seed, device, batch)
    print(f'  MD and CSRD fit, CSRD blocks {csrd.layers}', flush=True)

    train = collect(view, clean['regression'].to(device), batch)
    selection = collect(view, dev['regression'].to(device), batch)
    lr, history = fit_lr(train, selection, y[split_ids['regression']], dev_y[split_ids['regression_dev']],
                         config['lr'], seed, device)
    del train, selection
    save_json(directory / 'lr_history.json', history)
    print(f'  LR fit, best MSE {min(r["selection_mse"] for r in history):.5f}', flush=True)

    def pairs(images, truth, stage_seed):
        images = images.to(device)
        with torch.no_grad():
            logits = torch.cat([view(x) for x in images.split(batch)])
        # Use the existing train/selection pair builder with this run's PGD parameters.
        ids, original, changed = make_fit_pairs(
            view, images, truth, logits, torch.arange(len(images)),
            {'supervised_fit_attack': settings['supervised_fit_attack'], 'batch_size': batch},
            stage_seed,
        )
        return ids, torch.cat([original, changed]), np.repeat([0, 1], len(ids))

    fit_ids, pair_images, pair_y = pairs(clean['supervised'], y[split_ids['supervised']], seed + 2)
    dev_ids, dev_images, dev_targets = pairs(dev['supervised'], dev_y[split_ids['supervised_dev']], seed + 4)
    with torch.no_grad():
        lid_inputs = torch.cat([lid.vector(x)[1].cpu() for x in pair_images.split(batch)])
    lid.fit_linear(lid_inputs, pair_y, seed)
    dofa_config = config['dofa']
    dofa = DoFADetector(view, dofa_config)
    old_search = partial / directory.name / 'dofa_search.json' if partial else None
    print(f'  LID fit, {len(fit_ids)} training pairs. DoFA development set has {len(dev_ids)} pairs.', flush=True)
    if old_search is not None and old_search.is_file():
        search = read_json(old_search)
        dofa.scan = search['selected_scan']
        with torch.no_grad():
            values = torch.cat([dofa.vector(x).cpu() for x in pair_images.split(8)]).numpy()
        dofa.mean, dofa.std, dofa.weight, dofa.bias = fit_linear(values, pair_y, seed, dofa_config['logistic_max_iter'])
        print(f'  DoFA refit with the validation-selected scan {dofa.scan}', flush=True)
    else:
        search = dofa.fit_search(pair_images.cpu(), pair_y, dev_images.cpu(), dev_targets, seed, device)
    save_json(directory / 'dofa_search.json', search)
    save_json(directory / 'fit_details.json', {
        'counts': {role: len(ids) for role, ids in split_ids.items()},
        'successful_training_pair_positions': split_ids['supervised'][fit_ids.numpy()].tolist(),
        'successful_selection_pair_positions': split_ids['supervised_dev'][dev_ids.numpy()].tolist(),
        'lid_reference_positions': split_ids['reference'][refs.numpy()].tolist(),
        'csrd_reference_positions': split_ids['reference'][csrd.ids.numpy()].tolist(),
    })
    return FeatureSqueezingDetector(view, **config['fs']), md, lid, lr, csrd, dofa


@torch.no_grad()
def score_group(view, detectors, images, device, batch, role, expected=None, replay=None):
    fs, md, lid, lr, csrd, dofa = detectors
    parts = {method: [] for method in ('FS', 'LID', 'MD', 'LR', 'DoFA', 'CSRD', 'prediction')}
    near_ties = []
    layers = [*view.stages, *view.lr_layers, *csrd.layers]
    for start in range(0, len(images), batch):
        x = images[start:start + batch]
        if not torch.is_tensor(x):
            x = torch.from_numpy(x.copy())
        x = x.to(device)
        logits, maps = view.capture(x, layers, head=True)
        prediction = logits.argmax(1).cpu()
        if expected is not None:
            cached = torch.from_numpy(expected[start:start + len(x)])
            different = torch.where(prediction != cached)[0]
            if len(different):
                selected = logits[different.to(device)]
                margin = selected.amax(1).cpu() - selected.gather(1, cached[different].to(device)[:, None]).flatten().cpu()
                source_batch, source_images = replay
                for i in different.tolist():
                    row = start + i
                    begin = row // source_batch * source_batch
                    source = source_images(begin, begin + source_batch)
                    source = source if torch.is_tensor(source) else torch.from_numpy(source.copy())
                    verified = int(view(source.to(device))[row - begin].argmax())
                    if verified != int(cached[i]):
                        raise ValueError(f'{role}: source-batch replay differs from cache for sample {row}')
                near_ties.extend({'row': start + int(i), 'cache_prediction': int(cached[i]),
                                  'replayed_prediction': int(prediction[i]), 'logit_margin': float(d),
                                  'verified_source_batch_size': source_batch}
                                 for i, d in zip(different.tolist(), margin.tolist(), strict=True))
            prediction = cached
        features = [maps[name].mean((2, 3)).cpu() for name in view.stages]
        p = logits.softmax(1)
        fs_scores = torch.stack([(p - view(v).softmax(1)).abs().sum(1) for v in fs.squeeze(x)]).amax(0)
        lr_features = [maps[name].flatten(1) for name in view.lr_layers]
        vectors = torch.cat([v[:, int(.2 * v.shape[1]):int(.8 * v.shape[1])] for v in lr_features], 1)
        values = {
            'prediction': prediction.numpy(), 'FS': fs_scores.cpu().numpy(),
            'MD': (md_vectors(features, md, device) / md.scales).mean(1).numpy(),
            'LID': linear_score(lid_vectors(features, lid, device), lid.mean, lid.std, lid.weight, lid.bias).numpy(),
            'LR': (lr(vectors) - maps['head'].flatten(1)).square().mean(1).cpu().numpy(),
            'CSRD': csrd.score(x, prediction, maps), 'DoFA': linear_score(
                dofa.vector(x), dofa.mean, dofa.std, dofa.weight, dofa.bias).cpu().numpy(),
        }
        for method, array in values.items():
            parts[method].append(array)
        if (start // batch + 1) % 20 == 0 or start + batch >= len(images):
            print(f'  {role}: {min(start + batch, len(images))}/{len(images)}', flush=True)
    return {key: np.concatenate(arrays) for key, arrays in parts.items()}, near_ties


def read_cache(summary, model_hash, manifest, name, y, ids, clean):
    directory = Path(summary['path'])
    meta = read_json(directory / 'manifest.json')
    binding = meta['binding']
    path = directory / 'adv_images.float32.bin'
    target = directory / 'adversarial_predictions.int64.npy'
    if (meta['status'] != 'complete' or meta['completed_samples'] != len(y)
            or binding['classifier_sha256'] != model_hash or binding['attack']['name'] != name
            or binding['data_sha256'] != manifest['data_sha256']['test']
            or binding['split_sha256'] != manifest['splits']['test']['sha256']
            or path.stat().st_size != len(y) * 3 * 32 * 32 * 4
            or sha256_file(target) != meta['predictions_sha256']):
        raise ValueError(f'Incompatible or incomplete {manifest["dataset"]} attack cache: {directory}')
    np.testing.assert_array_equal(np.load(directory / 'indices.int64.npy'), ids)
    np.testing.assert_array_equal(np.load(directory / 'labels.int64.npy'), y)
    np.testing.assert_array_equal(np.load(directory / 'clean_predictions.int64.npy'), clean)
    return (np.memmap(path, mode='r', dtype=np.float32, shape=(len(y), 3, 32, 32)),
            np.load(target), str(directory), binding['batch_size'])


def evaluate(config, directory, name, data, manifest, previous, device, partial):
    start = perf_counter()
    opts, seed = config['evaluation'], config['seed']
    folder = directory / name
    folder.mkdir()
    prior = previous[name]
    checkpoint = Path(prior['classifier']['checkpoint'])
    model_hash = sha256_file(checkpoint)
    if model_hash != prior['classifier']['checkpoint_sha256']:
        raise ValueError(f'Classifier weight hash changed: {checkpoint}')
    model_spec = {**config['model'], 'arch': config['training']['models'][name]['arch'], 'checkpoint': str(checkpoint)}
    model, _ = load_classifier({'model': model_spec}, device)
    view = FeatureView(model, config['features'][name]).eval()
    print(f'{name}: fitting detectors', flush=True)
    y, dev_y = labels(data['fit']), labels(data['selection'])
    ref, remaining = draw(y, opts['reference_fit_size'], seed + 10)
    reg, rest = draw(y[remaining], opts['regression_fit_size'], seed + 11)
    sup, _ = draw(y[remaining[rest]], opts['supervised_fit_size'], seed + 12)
    dev_reg, dev_remaining = draw(dev_y, opts['regression_selection_size'], seed + 13)
    dev_sup, _ = draw(dev_y[dev_remaining], opts['supervised_selection_size'], seed + 14)
    split_ids = dict(reference=ref, regression=remaining[reg], supervised=remaining[rest][sup],
                     regression_dev=dev_reg, supervised_dev=dev_remaining[dev_sup])
    save_json(folder / 'fit_splits.json', {
        role: np.asarray(data['selection' if role.endswith('_dev') else 'fit'].indices)[ids].tolist()
        for role, ids in split_ids.items()
    })
    clean = {key: native_images(data['fit'], split_ids[key]) for key in ('reference', 'regression', 'supervised')}
    dev = {key: native_images(data['selection'], split_ids[key + '_dev']) for key in ('regression', 'supervised')}
    detectors = fit_detectors(config, view, clean, dev, y, dev_y, split_ids, folder, device, partial)
    del clean, dev
    test_y, test_ids = labels(data['test']).numpy(), np.asarray(data['test'].indices)
    clean_preds = np.load(resolve_path(config['paths']['output']) / name / 'clean_predictions.int64.npy')
    np.testing.assert_equal(prior['classifier']['clean_predictions_sha256'],
                            sha256_file(resolve_path(config['paths']['output']) / name / 'clean_predictions.int64.npy'))
    take = np.arange(opts['test_limit'] or len(test_y))
    batch = opts['batch_size']
    calibration, _ = score_group(view, detectors, native_images(data['calibration'], np.arange(len(data['calibration']))),
                                 device, batch, 'calibration')
    clean_batch = config['training']['models'][name]['batch_size']
    source_clean = lambda lo, hi: native_images(data['test'], np.arange(lo, min(hi, len(test_y))))
    clean_scores, clean_ties = score_group(view, detectors, native_images(data['test'], take), device, batch,
                                            'test clean', clean_preds[take], (clean_batch, source_clean))
    np.testing.assert_array_equal(clean_scores.pop('prediction'), clean_preds[take])
    thresholds = {method: calibrate_threshold(calibration[method], opts['target_fpr']) for method in clean_scores}
    save_json(folder / 'thresholds.json', thresholds)
    rows, caches, ties = [], {}, {'clean': clean_ties}
    prior_rows = read_partial_model(partial, name, thresholds, folder, clean_scores, clean_ties)
    prior_audit = partial / name / 'audit.json' if partial else None
    reused_ties = read_json(prior_audit).get('prediction_near_ties', {}) if prior_audit and prior_audit.is_file() else {}
    np.savez_compressed(folder / 'clean_scores.npz', indices=test_ids[take], labels=test_y[take],
                        prediction=clean_preds[take], **clean_scores)
    for attack in config['attacks']:
        images, pred, caches[attack], source_batch = read_cache(
            prior['attacks'][attack], model_hash, manifest, attack, test_y, test_ids, clean_preds)
        recovered = partial / name / f'{attack}_scores.npz' if attack in prior_rows else None
        if recovered is not None and recovered.is_file():
            with np.load(recovered, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['indices'], test_ids[take])
                np.testing.assert_array_equal(saved['prediction'], pred[take])
                np.testing.assert_array_equal(saved['labels'], test_y[take])
                scores = {method: saved[method] for method in clean_scores}
            ties[attack] = reused_ties.get(attack, [])
            shutil.copyfile(recovered, folder / recovered.name)
            print(f'  {attack}: reused validated scores', flush=True)
        else:
            scores, ties[attack] = score_group(view, detectors, images[:len(take)], device, batch,
                                                attack, pred[take], (source_batch, lambda lo, hi: images[lo:hi]))
            np.testing.assert_array_equal(scores.pop('prediction'), pred[take])
            np.savez_compressed(folder / f'{attack}_scores.npz', indices=test_ids[take], labels=test_y[take],
                                prediction=pred[take], **scores)
        for method, values in scores.items():
            stats = detection_metrics(clean_scores[method], values, clean_preds[take], pred[take],
                                      test_y[take], thresholds[method])
            tau = thresholds[method]['threshold']
            stats['tpr_all_generated'] = float(np.mean(values > (float('inf') if tau is None else tau)))
            rows.append(dict(model=name, detector=method, attack=attack, **stats))
        write_csv(folder / 'metrics.csv', rows)
    save_json(folder / 'audit.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': model_hash,
              'caches': caches, 'csrd': detectors[-2].audit, 'dofa_scan': detectors[-1].scan,
              'prediction_near_ties': ties, 'reused_score_roles': sorted(prior_rows),
              'seconds': perf_counter() - start})
    return rows


def read_partial_model(partial, name, thresholds, folder, clean_scores, clean_ties):
    if partial is None or clean_ties:
        return set()
    source = partial / name
    metrics = source / 'metrics.csv'
    if not metrics.is_file() or read_json(source / 'thresholds.json') != thresholds:
        return set()
    if read_json(source / 'dofa_search.json')['selected_scan'] != read_json(folder / 'dofa_search.json')['selected_scan']:
        return set()
    with np.load(source / 'clean_scores.npz', allow_pickle=False) as saved:
        if not all(np.array_equal(scores, saved[method]) for method, scores in clean_scores.items()):
            return set()
    with metrics.open(encoding='utf-8', newline='') as handle:
        return {row['attack'] for row in csv.DictReader(handle)}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--reuse-partial', help='Validate and reuse fully scored roles from an interrupted run')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    directory = create_run(config, f'{config["dataset"]["name"]}-detection')
    print(f'RUN_DIR={directory}', flush=True)
    torch.set_num_threads(config['cpu_threads'])
    seed_everything(config['seed'])
    device = choose_device(config['device'])
    data, manifest = build_data(config)
    source = resolve_path(config['paths']['output'])
    previous = read_json(source / 'summary.json')
    if manifest != read_json(source / 'splits.json'):
        raise ValueError('Fallback to a different dataset or split is forbidden')
    binding = {'source_run': str(source), 'splits_sha256': sha256_file(source / 'splits.json'),
               'summary_sha256': sha256_file(source / 'summary.json')}
    partial = resolve_path(args.reuse_partial) if args.reuse_partial else None
    if partial is not None:
        old = load_config(partial / 'config.yaml')
        old['evaluation'].pop('cached_prediction_tie_tolerance', None)
        if old != config or any(read_json(partial / 'inputs.json')[k] != v for k, v in binding.items()):
            raise ValueError('Cannot reuse data from a differently configured run')
    save_json(directory / 'inputs.json', {**binding, 'reused_partial_run': str(partial) if partial else None,
              'script_sha256': sha256_file(Path(__file__))})
    all_rows = []
    try:
        with threadpool_limits(limits=config['cpu_threads']):
            for name in config['evaluation']['models']:
                all_rows.extend(evaluate(config, directory, name, data, manifest, previous, device, partial))
                write_csv(directory / 'metrics.csv', all_rows)
    except BaseException as error:
        finish_run(directory, 'failed', error=str(error))
        raise
    finish_run(directory, 'evaluation_complete', rows=len(all_rows), exploratory_subset=bool(config['evaluation']['test_limit']))


if __name__ == '__main__':
    main()
