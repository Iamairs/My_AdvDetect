"""Confirm the fixed two-branch selector on an additional existing classifier and cache."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR100
from torchvision.transforms import Compose, Resize, ToTensor
import yaml

from diagnose import ROOT, read_csv, read_json, write_csv
from ensemble import actual_cost, partition_calibration, rescale
from equal_budget import evaluate_scores, prior_run
from geometry import format_key, score, select
from report_budget import paired_macro, recount

DEFAULT = 'configs/experiments/studies/aspect_reference/cifar100_csrd_ensemble_confirmation.yaml'


def batched_subset(dataset, ids, n):
    for i in range(0, len(ids), n):
        yield torch.stack([dataset[j][0] for j in ids[i:i + n]])


def array_hash(data):
    return hashlib.sha256(np.asarray(data, dtype='<i8').tobytes()).hexdigest()


def validate_payload(payload, expected_ids, dataset, n, epsilon, attack):
    identity = np.asarray(payload['ids'], dtype=np.int64)
    np.testing.assert_array_equal(identity, expected_ids)
    if 'labels' in payload:
        np.testing.assert_array_equal(payload['labels'].numpy(), np.asarray(dataset.targets)[expected_ids])
    view = payload['images' if 'images' in payload else 'adversarial']
    if view.shape != (len(identity), 3, 224, 224) or view.dtype != torch.float32:
        raise ValueError(f'Invalid archived tensor shape or dtype for {attack}')
    max_difference = 0.
    for i, original in enumerate(batched_subset(dataset, identity, n)):
        start = i * n
        data = view[start:start + len(original)]
        if not torch.isfinite(data).all() or data.min() < 0 or data.max() > 1:
            raise ValueError(f'{attack} data has invalid pixel values')
        if 'originals' in payload:
            torch.testing.assert_close(payload['originals'][start:start + len(original)], original, atol=0, rtol=0)
        max_difference = max(max_difference, float((original - data).abs().max()))
    if max_difference > epsilon + 1e-6:
        raise ValueError(f'{attack} exceeds the budget in archive metadata')
    return view, max_difference


def report(output, rows, paired, official, fit_ids, normalization, calibration):
    text = ['# 固定双分支 CSRD 在 CIFAR-100 / ResNet50 的复验', '',
            '本轮预先固定两种正常图选层规则和最大值融合。在未参与此前两分支比较的模型与数据组合上复用已有缓存。',
            '缓存基于历史 1,000 张开发图。它们与本轮的参考、选层和校准全都互斥。官方测试集单独用于复核正常误报。'
            '历史分类器的训练索引未独立验明。', '',
            f'参考图 {fit_ids:,} 张。两个分支使用相同的参考身份。正常尺度拟合用 {normalization} 张，最终报警线估计用 {calibration} 张。', '',
            '| 配置 | 层及维数 | QP 次数 | 同误报检出 | AUROC | 冻结阈值检出 / 缓存正常图误报 | 官方正常测试集误报 | 同误报配对差（百分点） |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    rates = {r['method']: r for r in official}
    for name, values in paired.items():
        subset = [r for r in rows if r['method'] == name]
        avg = lambda field: np.mean([r[field] / r['n_success'] for r in subset])
        area = np.mean([r['auroc'] for r in subset])
        bound = f"{100*values['delta']:+.2f} [{100*values['low']:+.2f}, {100*values['high']:+.2f}]"
        text.append(f"| {name} | {subset[0]['key']} | {values['qps']} | {avg('matched_hits'):.2%} | {area:.4f} | "
                    f"{avg('frozen_hits'):.2%} / {subset[0]['frozen_fp']/subset[0]['n_normal']:.2%} | "
                    f"{rates[name]['false_alarms']/rates[name]['n']:.2%} | {bound} |")
    text.extend(['', '同误报指每个方法均用 5% 缓存正常图误报的诊断工作点，配对差相对于固定旧三阶段。',
                 '官方正常测试集列始终使用独立校准阈值。', '', '- [逐条件指标](evaluation.csv)',
                 '- [官方测试集上的误报和保留准确率](official_clean.csv)', '- [输入和分割审计](audit.json)', ''])
    (output / 'report.md').write_text('\n'.join(text), encoding='utf-8')


def verify(output):
    audit = read_json(output / 'audit.json')
    lock_file = output / 'locked_before_cache.json'
    lock = read_json(lock_file)
    if hashlib.sha256(lock_file.read_bytes()).hexdigest() != audit['lock_sha256']:
        raise ValueError('Choice digest mismatch')
    if hashlib.sha256((output / 'normal_trials.csv').read_bytes()).hexdigest() != lock['trial_sha256']:
        raise ValueError('Choice input digest mismatch')
    table = read_csv(output / 'evaluation.csv')
    config = yaml.safe_load((output / 'config.yaml').read_text(encoding='utf-8'))
    clean = read_csv(output / 'official_clean.csv')
    with np.load(output / 'scores.npz', allow_pickle=False) as archive:
        for entry in clean:
            method = entry['method']
            expected = [row for row in table if row['method'] == method]
            checked, _, _, _ = recount(archive[method], archive['predictions'], archive['labels'], config['target_fpr'])
            for row, repeat in zip(expected, checked, strict=True):
                for metric, value in repeat.items():
                    np.testing.assert_allclose(float(row[metric]), value, rtol=1e-10, atol=1e-10)
            official = archive[f'official_{method}']
            flagged = official > float(expected[0]['threshold'])
            correct = archive['official_labels'] == archive['official_logits']
            assert len(flagged) == int(entry['n']) and int(flagged.sum()) == int(entry['false_alarms'])
            assert int(correct.sum()) == int(entry['clean_correct'])
            assert int((correct & ~flagged).sum()) == int(entry['correct_and_retained'])
    print(f'Independently rechecked {len(table)} evaluation rows and {len(clean)} official clean rows.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        return
    experiment = prior_run.config(ROOT / args.config)
    confirm = experiment['confirmation']
    prior = ROOT / experiment['discovery_run']
    aa_run, pgd_run = [ROOT / confirm[f'{key}_run'] for key in ('autoattack', 'pgd')]
    existing_cfg = yaml.safe_load((prior / 'config.yaml').read_text(encoding='utf-8'))
    clf_cfg = yaml.safe_load((aa_run / 'config.yaml').read_text(encoding='utf-8'))
    pgd_cfg = yaml.safe_load((pgd_run / 'config.yaml').read_text(encoding='utf-8'))
    manifest = read_json(aa_run / 'splits.json')
    pgd_manifest = read_json(pgd_run / 'splits.json')
    snapshot = ROOT / existing_cfg['source_snapshot']
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.cifar import stratified_partition
    from advdetect.models.classifier import load_classifier
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import fit_transform, transform

    root = ROOT / clf_cfg['dataset']['root']
    view = Compose([Resize((224, 224)), ToTensor()])
    dataset = CIFAR100(str(root), train=True, download=False, transform=view)
    official = CIFAR100(str(root), train=False, download=False, transform=view)
    targets = np.asarray(dataset.targets)
    digest = hashlib.sha256(dataset.data.tobytes())
    digest.update(targets.astype('<i8').tobytes())
    data_hash = digest.hexdigest()
    if data_hash != manifest['data_sha256'] or data_hash != pgd_manifest['data_sha256']:
        raise ValueError('CIFAR-100 data differs from the cache source')
    clf_cfg['model']['checkpoint'] = str(ROOT / clf_cfg['model']['checkpoint'])
    weight_hash = sha256_file(Path(clf_cfg['model']['checkpoint']))
    for directory in (aa_run, pgd_run):
        if weight_hash != read_json(directory / 'classifier.json')['sha256']:
            raise ValueError('Classifier identity differs from the cached inputs')
    if manifest['splits']['dev_evaluate']['indices'] != pgd_manifest['splits']['dev_evaluate']['indices']:
        raise ValueError('The two caches refer to different images')
    refs_ids, select_ids, cal_ids, ev_ids = (np.asarray(manifest['splits'][key]['indices']) for key in
                                            ('reference', 'unused_classifier_selection', 'dev_threshold', 'dev_evaluate'))
    model_ids = set(manifest['splits']['model']['indices'])
    id_sets = [set(x) for x in (refs_ids, select_ids, cal_ids, ev_ids)]
    if sum(map(len, id_sets)) != len(set.union(*id_sets)) or any(model_ids & subset for subset in id_sets):
        raise ValueError('Normal preparation and cache evaluation identities overlap')
    used, _ = stratified_partition(targets[select_ids], confirm['selection_count'], existing_cfg['seed'])
    sel_ids = select_ids[used]
    n = confirm['batch_size']
    create_settings = {**experiment, 'output_root': str(ROOT / experiment['output_root'])}
    output = create_run(create_settings, 'csrd-cifar100-confirmation')
    print(f'RUN_DIR={output}', flush=True)
    try:
        device = torch.device(existing_cfg['device'])
        torch.set_num_threads(4)
        model, _ = load_classifier(clf_cfg, device)
        points = prior_run.discover(model, next(batched_subset(dataset, refs_ids[:2], n)).to(device), 100)
        _, reference = prior_run.capture(model, points, batched_subset(dataset, refs_ids, n), device)
        usable, _ = prior_run.unique_representations(points, reference)
        points, reference = [points[i] for i in usable], [reference[i] for i in usable]
        stage_logits, selection = prior_run.capture(model, points, batched_subset(dataset, sel_ids, n), device)
        refs = np.stack([np.flatnonzero(targets[refs_ids] == label) for label in range(100)])
        if refs.shape != (100, existing_cfg['reference_count']):
            raise ValueError('Reference identities are not balanced by class')
        params, train, dev = [], [], []
        for raw, holdout in zip(reference, selection, strict=True):
            with threadpool_limits(limits=2):
                component = fit_transform(raw, confirm['width'])
                params.append(component)
                train.append(transform(raw, component).numpy())
                dev.append(transform(holdout, component).numpy())
        print(f'{len(points)} discovered positions. Reference and development features ready.', flush=True)
        with threadpool_limits(limits=2):
            roles, trials, pools, cka = select(reference, targets[refs_ids], train, dev, refs, stage_logits,
                                               targets[sel_ids], sel_ids, existing_cfg, confirm, confirm['geometry'],
                                               prior_run.qp_score, prior_run.CertifiedSimplexQP)
        baseline = [i for i, point in enumerate(points) if point.path in confirm['baseline_paths']]
        if len(baseline) != 3:
            raise ValueError('The fixed comparison path could not be recovered')
        choices = {'baseline_fixed': [baseline, [32, 32, 32]],
                   **{name: roles[name] for name in (*confirm['branches'], 'uniform_balanced')}}
        write_csv(output / 'normal_trials.csv', trials)
        lock = output / 'locked_before_cache.json'
        normal_fit, alarms = partition_calibration(cal_ids, experiment['ensemble']['seed'])
        save_json(lock, dict(choices=choices, pools=pools, alignment=cka, hooked_paths=[x.path for x in points],
                             branch_recipe='max', branches=confirm['branches'],
                             hashes=dict(ref=array_hash(refs_ids), selection=array_hash(sel_ids),
                                         normalization=array_hash(cal_ids[normal_fit]), calibration=array_hash(cal_ids[alarms])),
                             trial_sha256=sha256_file(output / 'normal_trials.csv')))
        print(f'{len(trials)} clean-only configurations. Selection locked before accessing cached tensors.', flush=True)

        used = sorted({i for layers, _ in choices.values() for i in layers})

        def collect(batches):
            logits, raw = prior_run.capture(model, [points[i] for i in used], batches, device)
            return logits, {i: transform(value, params[i]).numpy() for i, value in zip(used, raw, strict=True)}

        normal_ids = np.r_[cal_ids, ev_ids]
        normal_logits, natural = collect(batched_subset(dataset, normal_ids, n))
        joined = [natural]
        pred = [normal_logits[len(cal_ids):].argmax(axis=1)]
        audits = {}
        cases = ('pgd', 'autoattack')
        paths = [pgd_run / 'common_pgd.pt', aa_run / 'evaluation.pt']
        for case, filename, config in zip(cases, paths, (pgd_cfg, clf_cfg), strict=True):
            archive = torch.load(filename, map_location='cpu', weights_only=True, mmap=True)
            if 'attack' in archive and archive['attack'] != config['attack']:
                raise ValueError('Saved PGD cache settings differ from run metadata')
            image, difference = validate_payload(archive, ev_ids, dataset, n, float(config['attack']['epsilon']), case)
            result, features = collect(image.split(n))
            if 'clean_logits' in archive:
                np.testing.assert_array_equal(normal_logits[len(cal_ids):].argmax(axis=1), archive['clean_logits'].argmax(1))
                np.testing.assert_array_equal(result.argmax(axis=1), archive['adversarial_logits'].argmax(1))
            joined.append(features)
            pred.append(result.argmax(axis=1))
            audits[case] = dict(rows=len(ev_ids), sha256=sha256_file(filename), max_difference=difference)
            del archive, image
            print(f'{case} cache scored and matched to source identities.', flush=True)

        test_ids = np.arange(len(official))
        if confirm['official_test_count'] != len(official):
            test_ids = np.asarray(stratified_partition(official.targets, confirm['official_test_count'], existing_cfg['seed'])[0])
        clean_test_logits, clean_test = collect(batched_subset(official, test_ids, n))
        out_labels = np.asarray(official.targets)[test_ids]
        predictions = np.stack(pred)
        merged = {i: np.concatenate([block[i] for block in (*joined, clean_test)]) for i in used}
        classifier_labels = np.r_[normal_logits.argmax(axis=1), predictions[1:].ravel(), clean_test_logits.argmax(axis=1)]
        by_key, raw_scores, clean_scores = {}, {}, {}
        with threadpool_limits(limits=2):
            for choice, (blocks, dims) in choices.items():
                key = format_key(blocks, dims)
                if key not in by_key:
                    by_key[key] = score(train, merged, classifier_labels, refs, blocks, dims, existing_cfg,
                                        prior_run.qp_score, prior_run.CertifiedSimplexQP)
                a = by_key[key]
                raw_scores[choice] = a, key

        branch_names = list(dict.fromkeys(raw_scores[m][1] for m in confirm['branches']))
        branches = [by_key[key] for key in branch_names]
        stack = np.stack(branches)[:, None, :]
        norm_idx = np.r_[normal_fit, np.zeros(stack.shape[-1] - len(normal_fit), dtype=bool)]
        fused = rescale(stack, norm_idx)[:, 0].max(axis=0)
        raw_scores['fixed_two_branch_max'] = fused, ' + '.join(branch_names)
        prepare = np.r_[np.flatnonzero(alarms), np.arange(len(cal_ids), len(cal_ids) + len(ev_ids))]
        rows, clean_rows, paired, outcome = [], [], {}, {}
        for method, (values, key) in raw_scores.items():
            pred_rows = [values[prepare]]
            cal_values = values[np.flatnonzero(alarms)]
            for case_index in range(len(cases)):
                start = len(normal_ids) + case_index * len(ev_ids)
                pred_rows.append(np.r_[cal_values, values[start:start + len(ev_ids)]])
            scoring = np.stack(pred_rows)
            alpha = existing_cfg['target_fpr']
            yielded = list(evaluate_scores(scoring, predictions, targets[ev_ids], len(cal_values), cases, alpha))
            verified, masks, decisions, _ = recount(scoring, predictions, targets[ev_ids], alpha)
            for row, check in zip(yielded, verified, strict=True):
                for metric, value in check.items():
                    np.testing.assert_allclose(row[metric], value, rtol=1e-10, atol=1e-10)
                rows.append(dict(method=method, key=key, **row))
            if method == 'baseline_fixed':
                compare = decisions
            delta = (decisions[1:].astype(float) - compare[1:]) * masks
            low, high = paired_macro(delta, masks, ev_ids, experiment['ensemble']['seed'])
            n_qp, dims, _ = actual_cost(branch_names if method == 'fixed_two_branch_max' else [key])
            paired[method] = dict(qps=n_qp, dimensions=dims,
                                  delta=float((delta.sum(axis=1) / masks.sum(axis=1)).mean()), low=float(low), high=float(high))
            test_value = values[-len(test_ids):]
            threshold = yielded[0]['threshold']
            correct = clean_test_logits.argmax(axis=1) == out_labels
            rejected = test_value > threshold
            clean_rows.append(dict(method=method, n=len(test_ids), false_alarms=int(rejected.sum()),
                                   clean_correct=int(correct.sum()), correct_and_retained=int((correct & ~rejected).sum())))
            outcome[method] = scoring
            clean_scores[method] = test_value
        write_csv(output / 'evaluation.csv', rows)
        write_csv(output / 'official_clean.csv', clean_rows)
        np.savez_compressed(output / 'scores.npz', predictions=predictions, labels=targets[ev_ids], ev_ids=ev_ids,
                            official_ids=test_ids, official_labels=out_labels, official_logits=clean_test_logits.argmax(axis=1),
                            **outcome, **{f'official_{k}': v for k, v in clean_scores.items()})
        save_json(output / 'audit.json', dict(lock_sha256=sha256_file(lock), train_data_sha256=data_hash, checkpoint_sha256=weight_hash,
                                             cache=audits, scene_overlap=False, paired=paired, verified_metrics=len(rows),
                                             normal_fit=int(normal_fit.sum()), alarms=int(alarms.sum())))
        report(output, rows, paired, clean_rows, len(refs_ids), int(normal_fit.sum()), int(alarms.sum()))
    except Exception as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
