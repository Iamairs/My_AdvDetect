"""Apply the locked MSTAR selection rules to a second dataset with existing caches."""
from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch
import yaml

from diagnose import ROOT, read_json, write_csv
from equal_budget import evaluate_scores, prior_run
from geometry import format_key, score, select

DEFAULT = 'configs/experiments/studies/aspect_reference/cifar10_csrd_geometry_transfer.yaml'


def tensor_batches(data, size):
    yield from data.split(size)


def id_hash(data):
    return hashlib.sha256(np.asarray(data, dtype='<i8').tobytes()).hexdigest()


def read_view(source, partial, case, clean, labels, provenance, epsilon, hash_file):
    path = source / f'test_{case}_8000_8px' / f'{case}.pt'
    second = partial / f'generated_{case}.pt'
    output = torch.empty_like(clean)
    used = np.zeros(len(clean), dtype=bool)
    audit = {}
    for cache_path, identity in ((path, 'cached'), (second, 'new')):
        payload = torch.load(cache_path, map_location='cpu', weights_only=True)
        ids = np.asarray(payload['ids'], dtype=np.int64)
        if ids.ndim != 1 or np.any((ids < 0) | (ids >= len(used))):
            raise ValueError(f'{case} test IDs are outside the dataset')
        if len(np.unique(ids)) != len(ids) or np.any(used[ids]):
            raise ValueError(f'{case} duplicate test identity')
        if len(ids) != provenance[f'{identity}_attack_ids']:
            raise ValueError(f'{case} saved row count differs')
        if identity == 'new' and id_hash(ids) != provenance['new_ids_sha256']:
            raise ValueError(f'{case} supplemented IDs differ')
        if identity == 'cached' and case == 'pgd' and id_hash(ids) != provenance['cached_ids_sha256']:
            raise ValueError('PGD original cache order differs')
        used[ids] = True
        torch.testing.assert_close(payload['labels'].long().reshape(-1), torch.as_tensor(labels[ids]), rtol=0, atol=0)
        torch.testing.assert_close(payload['originals'].float(), clean[ids], rtol=0, atol=0)
        view = payload['adversarial']
        if view.dtype != torch.float32 or not torch.isfinite(view).all() or not (0 <= view.min() <= view.max() <= 1):
            raise ValueError(f'{case} input data out of range or invalid precision')
        observed = float((view - clean[ids]).abs().max())
        if observed > epsilon + 1e-6:
            raise ValueError(f'{case} stored view exceeds the recorded budget')
        output[ids] = view
        audit[identity] = dict(rows=len(ids), input_sha256=hash_file(cache_path), id_sha256=id_hash(ids), max_difference=observed)
    if not used.all():
        raise ValueError(f'{case} cache does not cover the official test set')
    return output, audit


def summarize(out, rows, choices):
    lines = ['# CIFAR-10 上的跨数据集验证', '',
             '载入已有 CIFAR-10 / ResNet18 分类器和官方测试集的两组现成缓存。几何选层规则和搜索参数沿用 MSTAR 设置。',
             'CSRD 的参考、选择和校准均按官方训练集分开取样。该分类器的训练索引缺少可核验记录。',
             'CIFAR-10 测试集曾用于旧实验，此处衡量规则跨数据集迁移。', '',
             '| 规则 | 层及维数 | 同误报检出 | AUROC | 独立阈值检出 / 正常误报 |',
             '|---|---|---:|---:|---:|']
    for rule in choices:
        group = [row for row in rows if row['method'] == rule]
        rate = np.mean([r['matched_hits'] / r['n_success'] for r in group])
        area = np.mean([r['auroc'] for r in group])
        frozen = np.mean([r['frozen_hits'] / r['n_success'] for r in group])
        false = group[0]['frozen_fp'] / group[0]['n_normal']
        lines.append(f"| {rule} | {group[0]['key']} | {rate:.2%} | {area:.4f} | {frozen:.2%} / {false:.2%} |")
    lines.extend(['', '- [冻结候选与选择](locked_before_cache.json)', '- [逐条件指标](evaluation.csv)',
                  '- [数据指纹与缓存完整性](audit.json)', ''])
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    experiment = prior_run.config(ROOT / parser.parse_args().config)
    source = ROOT / experiment['discovery_run']
    base_run = ROOT / experiment['cifar_reference_run']
    settings = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf-8'))
    cifar = yaml.safe_load((base_run / 'config.yaml').read_text(encoding='utf-8'))
    prior = read_json(base_run / 'provenance.json')
    snapshot = ROOT / settings['source_snapshot']
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.cifar import build_data
    from advdetect.models.classifier import load_classifier
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform

    cifar['dataset']['root'] = str(ROOT / cifar['dataset']['root'])
    cifar['model']['checkpoint'] = str(ROOT / cifar['model']['checkpoint'])
    cifar['limits'] = {part: experiment[f'normal_{part}'] for part in ('fit', 'selection', 'calibration')}
    data, data_info = build_data(cifar)
    data_hash = data_info['data_sha256']
    if data_hash != {name: prior[f'{name}_data_sha256'] for name in ('train', 'test')}:
        raise ValueError('CIFAR source data differs from cache provenance')
    checkpoint = sha256_file(ROOT / cifar['model']['checkpoint'])
    if checkpoint != prior['classifier_checkpoint_sha256']:
        raise ValueError('CIFAR checkpoint does not match cache provenance')
    sets = [set(data[part].indices) for part in ('fit', 'selection', 'calibration')]
    if len(set.union(*sets)) != sum(map(len, sets)):
        raise ValueError('Detector development splits overlap')

    study = experiment['equal_budget']
    device = torch.device(settings['device'])
    torch.set_num_threads(4)
    model, _ = load_classifier(cifar, device)
    name = 'csrd-cifar10-identity' if experiment['geometry'].get('identity') else 'csrd-cifar10-transfer'
    out = create_run({**experiment, 'output_root': str(ROOT / experiment['output_root'])}, name)
    print(f'RUN_DIR={out}', flush=True)
    try:
        points = prior_run.discover(model, torch.stack([data['fit'][i][0] for i in range(2)]).to(device), 10)
        n = settings['batch_size']
        _, raw_fit = prior_run.capture(model, points, prior_run.clean_batches(data['fit'], n), device)
        keep, _ = prior_run.unique_representations(points, raw_fit)
        points, raw_fit = [points[i] for i in keep], [raw_fit[i] for i in keep]
        normal_logits, change = prior_run.capture(model, points, prior_run.clean_batches(data['selection'], n), device)
        normal, cal, ev = [np.asarray(data[s].source.targets)[data[s].indices] for s in ('selection', 'calibration', 'test')]
        fit_labels = np.asarray(data['fit'].source.targets)[data['fit'].indices]
        width = study['width']
        with threadpool_limits(limits=2):
            fitted = [fit_transform(x, width) for x in raw_fit]

            def transform_all(parts):
                return [transform(x, fn).numpy() for x, fn in zip(parts, fitted, strict=True)]

            train, dev = [transform_all(part) for part in (raw_fit, change)]
            refs = prior_run.normal_references(train, fit_labels, settings, choose_medoids)
            roles, trials, pools, alignment = select(raw_fit, fit_labels, train, dev, refs, normal_logits, normal,
                                                     np.asarray(data['selection'].indices), settings, study,
                                                     experiment['geometry'], prior_run.qp_score, prior_run.CertifiedSimplexQP)
            size_config = {**settings, 'candidate_widths': [width]}
            full, _, _, _ = prior_run.deploy(train, dev, refs, normal, normal_logits, np.asarray(data['selection'].indices),
                                              None, size_config)
        all_choice = full[width]['selected']
        fixed = [i for i, item in enumerate(points) if item.path in ('layer2.1', 'layer3.1', 'layer4.1')]
        if len(fixed) != 3:
            raise ValueError('Legacy CIFAR-10 stage paths could not be resolved')
        roles = {'baseline_auto': [all_choice, list(prior_run.dimensions(width, all_choice))],
                 'baseline_fixed': [fixed, [width // 3] * 3], **roles}
        write_csv(out / 'normal_trials.csv', trials)
        lock = out / 'locked_before_cache.json'
        save_json(lock, dict(normal_only=True, rules=roles, candidate_paths=[p.path for p in points], pools=pools,
                             cka=alignment, source_selection_sha256=sha256_file(out / 'normal_trials.csv'),
                             fit_indices_sha256=id_hash(data['fit'].indices)))
        print(f'{len(points)} discovered blocks; {len(trials)} geometry score configurations locked', flush=True)

        cal_logits, cal_features = prior_run.capture(model, points, prior_run.clean_batches(data['calibration'], n), device)
        images = torch.stack([data['test'][i][0] for i in range(len(data['test']))])
        clean_logits, raw_evaluation = prior_run.capture(model, points, tensor_batches(images, n), device)
        test_features = [transform_all(raw_evaluation)]
        predictions = [clean_logits.argmax(axis=1)]
        cal_index = cal_logits.argmax(axis=1)
        cases = ('pgd', 'autoattack')
        audit = {}
        for case in cases:
            legacy = cifar['layer_study']
            view, proof = read_view(ROOT / legacy['source_attack_run'], base_run, case, images, ev, prior,
                                    float(legacy[case]['epsilon']), sha256_file)
            logits, raw_view = prior_run.capture(model, points, tensor_batches(view, n), device)
            predictions.append(logits.argmax(axis=1))
            test_features.append(transform_all(raw_view))
            audit[case] = proof
        pred = np.stack(predictions)
        calibration = transform_all(cal_features)
        labels = np.r_[cal_index, pred.reshape(-1)]
        query = [np.concatenate(x) for x in zip(calibration, *test_features, strict=True)]
        computed, metrics, arrays = {}, [], {}
        with threadpool_limits(limits=2):
            for method, (blocks, dims) in roles.items():
                key = format_key(blocks, dims)
                if key not in computed:
                    scores = score(train, query, labels, refs, blocks, dims, settings, prior_run.qp_score, prior_run.CertifiedSimplexQP)
                    # Only the normal view needs a real calibration score.
                    cal_values, test_values = scores[:len(cal)], scores[len(cal):].reshape(pred.shape)
                    computed[key] = np.concatenate([np.broadcast_to(cal_values, (len(pred), len(cal))), test_values], axis=1)
                arrays[method] = computed[key]
                for row in evaluate_scores(computed[key], pred, ev, len(cal), cases, settings['target_fpr']):
                    metrics.append(dict(method=method, key=key, **row))
        write_csv(out / 'evaluation.csv', metrics)
        np.savez_compressed(out / 'evaluation.npz', ids=np.asarray(data['test'].indices), labels=ev, prediction=pred, **arrays)
        save_json(out / 'audit.json', dict(lock_sha256=sha256_file(lock), checkpoint_sha256=checkpoint,
                                          data_hashes=data_hash, caches=audit, normal_split_sizes={k: len(v) for k, v in data.items()},
                                          detector_split_hashes={k: id_hash(v.indices) for k, v in data.items()}))
        summarize(out, metrics, roles)
    except Exception as exc:
        finish_run(out, 'failed', error=str(exc))
        raise
    finish_run(out, 'complete')


if __name__ == '__main__':
    main()
