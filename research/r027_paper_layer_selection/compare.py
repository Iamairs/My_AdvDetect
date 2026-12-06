"""Plug published layer or channel selection rules into otherwise fixed CSRD."""
from __future__ import annotations

import argparse
from functools import lru_cache
from math import ceil
from pathlib import Path
import random
import sys

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch
from torchvision.models.swin_transformer import SwinTransformer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'research' / name) for name in
                ('r025_csrd_selection_validation', 'r026_paper_detectors')]

from mstar_paper_detectors import load_benchmark, summarize
from metric_ablation import (
    Bank, calibrate_threshold, choose_device, create_run, finish_run, fit_scores,
    fit_transform, load_config, prior_run, read_data, read_json, resolve_path, save_json,
    sha256_file, transform, write_csv,
)
from advdetect.detectors.baselines.lr import upstream


def choose_lr(backbone, shape, count, seeds):
    """Use the vendored official selector and leave its feature slicing unused."""
    automator = upstream().LRAutomator(backbone, input_size=(1, *shape))
    state = random.getstate()
    layouts = {}
    try:
        for seed in seeds:
            random.seed(seed)
            layers = tuple(automator.generate_config(num_layers=count)['selected_names'])
            if len(layers) != count or len(set(layers)) != count:
                raise ValueError('Official LR selector returned an invalid layout')
            layouts[seed] = layers
    finally:
        random.setstate(state)
    return layouts, automator.layer_info


def channel_first(output, prefix, channels_last):
    if output.ndim == 3:
        return output[:, prefix:, :].transpose(1, 2)
    if output.ndim == 4 and channels_last:
        return output.permute(0, 3, 1, 2).flatten(2)
    return output.flatten(2) if output.ndim >= 3 else output.unsqueeze(-1)


def paired_channels(clean, changed):
    """SNS uses spatial mean absolute change. DDAP uses change in spatial maxima."""
    sns = (clean - changed).abs().mean(dim=2)
    ddap = (clean.amax(dim=2) - changed.amax(dim=2)).abs()
    return sns, ddap


@torch.inference_mode()
def capture(model, layers, sensitivity_layers, images, batch_size, device, clean=None):
    """Accumulate compact tensors in hooks, using a single forward for each input pair."""
    backbone = model.backbone
    prefix = int(getattr(backbone, 'num_prefix_tokens', 0))
    swin = isinstance(backbone, SwinTransformer)
    features, sns, ddap = ({}, {}, {})
    parts = [{layer: [] for layer in names} for names in (layers, sensitivity_layers, sensitivity_layers)]
    pair_count = 0

    def capture_layer(name, module):
        channels_last = swin and not isinstance(module, torch.nn.Conv2d)

        def hook(_module, _inputs, output):
            if not torch.is_tensor(output) or output.shape[0] != pair_count * (2 if clean is not None else 1):
                raise ValueError(f'Unrecognized batched representation at {name}')
            channels = channel_first(output.float(), prefix, channels_last)
            if clean is not None:
                original, channels = channels.split(pair_count)
                if name in sensitivity_layers:
                    sns[name], ddap[name] = paired_channels(original, channels)
            features[name] = channels.mean(dim=2)

        return module.register_forward_hook(hook)

    modules = dict(backbone.named_modules())
    handles = [capture_layer(name, modules[name]) for name in layers]
    predictions = []
    try:
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            if not torch.is_tensor(batch):
                batch = torch.from_numpy(batch.copy())
            pair_count = len(batch)
            model_input = batch if clean is None else torch.cat((clean[start:start + pair_count], batch))
            for part in (features, sns, ddap):
                part.clear()
            logits = model(model_input.to(device, memory_format=torch.channels_last))
            predictions.append(logits[-pair_count:].argmax(dim=1).cpu().numpy())
            for source, destination in zip((features, sns, ddap), parts, strict=True):
                for name in destination:
                    destination[name].append(source[name].cpu())
    finally:
        for handle in handles:
            handle.remove()
    packed = [{name: torch.cat(tensors) for name, tensors in section.items()} for section in parts]
    return np.concatenate(predictions), *packed


def layer_ranking(development, family, pairs, evidence, fraction, count):
    """Read only the allowed scenes and source attack family for each held-out fold."""
    offsets = {condition: development[pairs[condition][development]] for condition in family}
    if any(not len(ids) for ids in offsets.values()):
        raise ValueError('No successful cached pair in a development condition')
    for method, changes in evidence.items():
        stats, rows = {}, []
        levels = {}
        for layer, condition_values in changes.items():
            per_channel = np.mean([condition_values[condition][ids].mean(axis=0)
                                   for condition, ids in offsets.items()], axis=0)
            top_count = ceil(len(per_channel) * fraction)
            top = np.argsort(-per_channel, kind='stable')[:top_count]
            score = float(np.mean(per_channel[top]))
            levels[layer] = score
            rows.append(dict(method=method, layer=layer, score=score, channels=len(per_channel),
                             top_channels=top.tolist(),
                             source_pairs={condition: len(ids) for condition, ids in offsets.items()}))
            stats[f'{method}_{layer}'] = per_channel
        yield method, tuple(sorted(levels, key=lambda name: (-levels[name], name))[:count]), rows, stats


def scene_folds(root, manifest, labels, config):
    parent = {row['output']: row['parent_scene'] for row in read_json(root / 'conversion_manifest.json')['records']}
    scenes = np.array([parent[row['path']] for row in manifest['test']])
    if set(scenes) & {parent[row['path']] for row in manifest['train'] + manifest['calibration']}:
        raise ValueError('Test scenes overlap the clean fitting or calibration data')
    folds = list(StratifiedGroupKFold(config['folds'], shuffle=True, random_state=config['development_seed'])
                 .split(labels, labels, groups=scenes))
    for development, test in folds:
        if set(scenes[development]) & set(scenes[test]):
            raise ValueError('Development and evaluation scenes overlap')
    return scenes, folds


def evaluate_model(name, config, output):
    options = config['layer_selection']
    count, budget = options['layers'], options['total_dimensions']
    device = choose_device(config['device'])
    previous, baseline, manifest, checkpoint, classifier, val, test, labels, groups = load_benchmark(
        config, name, device,
    )
    root, classes, train, train_labels, train_rows = read_data({**baseline, 'split': 'train'})
    if train_rows != manifest['train']:
        raise ValueError('Reference training pool changed')
    frozen = baseline['features'][name]['stages']
    fixed = tuple(frozen[i - 1] for i in baseline['csrd']['stages'])
    discovered = prior_run.discover(classifier, train[:2].to(device), len(classes))
    candidates = tuple(dict.fromkeys(point.path for point in discovered if not point.pre))
    lr, lr_pool = choose_lr(classifier.backbone, train.shape[1:], count, options['layout_seeds'])
    published = tuple(options['sns_resnet18_published']) if name == 'resnet18' else ()
    taps = tuple(dict.fromkeys((*fixed, *candidates, *[path for layout in lr.values() for path in layout], *published)))
    static = {('fixed', -1): fixed, ('last_blocks', -1): candidates[-count:]}
    if published:
        static['SNS_published_suffix', -1] = published
    for seed, layout in lr.items():
        static['LR_official', seed] = layout
        draws = np.random.default_rng(seed).choice(len(candidates), count, replace=False)
        static['random_blocks', seed] = tuple(candidates[i] for i in sorted(draws))
    if len(fixed) != count or len(candidates) < count:
        raise ValueError('Matched layouts must use the same number of layers')
    print(f'{name}: {len(candidates)} candidate blocks, {len(taps)} feature taps', flush=True)
    scenes, folds = scene_folds(root, manifest, labels, options)
    settings = config['detector']
    state = previous / name / 'detectors.pt'
    identities = torch.load(state, map_location='cpu', weights_only=True, mmap=True)['CSRD']['reference_ids'].numpy()
    if not np.array_equal(train_labels.numpy()[identities], np.broadcast_to(np.arange(len(classes))[:, None],
                                                                            identities.shape)):
        raise ValueError('Reference identity class changed')
    ids = [row['id'] for row in manifest['calibration']]
    batch = config['feature_batch_size']
    cal_actual, cal_features, _, _ = capture(classifier, taps, (), val[ids], batch, device)
    test_actual, test_features, _, _ = capture(classifier, taps, (), test, batch, device)
    with np.load(previous / name / 'clean_scores.npz', allow_pickle=False) as saved:
        cal_pred = saved['calibration_predictions']
    clean_pred = groups[0][2]
    affected, attack_pred, success = {}, {}, {}
    replay = dict(calibration=int((cal_actual != cal_pred).sum()), clean=int((test_actual != clean_pred).sum()))
    evidence = {method: {layer: {} for layer in candidates} for method in ('SNS_channel', 'DDAP_channel')}
    for condition, filename, expected_clean, expected_adv in groups:
        np.testing.assert_array_equal(clean_pred, expected_clean)
        print(f'{name}: calculating layer responses for {condition}', flush=True)
        images = np.load(filename, mmap_mode='r', allow_pickle=False)
        actual, features, sns, ddap = capture(classifier, taps, candidates, images, batch, device, clean=test)
        affected[condition], attack_pred[condition] = features, expected_adv
        replay[condition] = int((actual != expected_adv).sum())
        success[condition] = (clean_pred == labels) & (expected_adv != labels)
        for method, changes in (('SNS_channel', sns), ('DDAP_channel', ddap)):
            for layer in candidates:
                evidence[method][layer][condition] = changes[layer].numpy()

    choices, channel_stats, tasks = [], {}, []
    for fold, (development, test_ids) in enumerate(folds):
        for family in ('pgd', 'autoattack'):
            source = tuple(c for c in affected if c.startswith(f'{family}_'))
            target = tuple(c for c in affected if c not in source)
            layouts = dict(static)
            ranking = []
            for method, layout, rows, channels in layer_ranking(
                development, source, success, evidence, options['sensitive_channel_fraction'], count,
            ):
                layouts[method, -1] = layout
                ranking.extend(rows)
                channel_stats.update({f'{fold}_{family}_{k}': v for k, v in channels.items()})
            choices.append(dict(fold=fold, source=source, target=target, development_ids=development.tolist(),
                                evaluation_ids=test_ids.tolist(), ranking=ranking,
                                layouts=[dict(method=m, seed=s, paths=list(layout)) for (m, s), layout in layouts.items()]))
            tasks.append((fold, family, test_ids, target, layouts))
    del evidence
    save_json(output / f'{name}_locked_layouts.json', dict(
        choices=choices, candidates=list(candidates), lr_probe=lr_pool, replay_mismatches=replay,
        calibration_ids=ids, checkpoint_sha256=sha256_file(checkpoint),
        reference_state_sha256=sha256_file(state), split_sha256=sha256_file(previous / 'split_manifest.json'),
        evaluation_cache=baseline['evaluation_cache']))
    np.savez_compressed(output / f'{name}_channel_statistics.npz', **channel_stats)

    required = tuple(dict.fromkeys(path for *_, layouts in tasks for layout in layouts.values() for path in layout))
    _, train_features, _, _ = capture(classifier, required, (), train, batch, device)
    conditions = tuple(affected)
    full = [cal_features, test_features, *[affected[c] for c in conditions]]
    limits = np.cumsum([len(val[ids]), *([len(labels)] * (len(full) - 1))])[:-1]
    predictions = np.concatenate([cal_pred, clean_pred, *[attack_pred[c] for c in conditions]])
    arrays = dict(labels=labels, scenes=scenes, clean_predictions=clean_pred,
                  **{f'{c}_predictions': attack_pred[c] for c in conditions})

    @lru_cache(maxsize=None)
    def representation(layer, width):
        fitted = fit_transform(train_features[layer], width)
        if fitted['std'].numel() != width:
            raise ValueError(f'Layer {layer} cannot provide {width} dimensions')
        refs = transform(train_features[layer], fitted).numpy()[identities]
        query = np.concatenate([transform(view[layer], fitted).numpy() for view in full], axis=0)
        return refs, query

    @lru_cache(maxsize=None)
    def score(layout):
        width, remainder = divmod(budget, len(layout))
        if remainder:
            raise ValueError('Feature budget cannot be allocated equally')
        references, queries = zip(*(representation(layer, width) for layer in layout), strict=True)
        bank = Bank.fit(np.concatenate(references, axis=-1), settings['eta'], settings['gap_limit'],
                        prior_run.CertifiedSimplexQP)
        fitted, _ = fit_scores(bank, np.concatenate(queries, axis=-1), predictions, width,
                               config['solver_batch_size'], rescore=False)
        blocks = np.split(fitted['value'], limits)
        key = f'layout_{score.cache_info().misses}'
        arrays.update({f'{key}_calibration': blocks[0], f'{key}_clean': blocks[1],
                       **{f'{key}_{c}': vals for c, vals in zip(conditions, blocks[2:], strict=True)}})
        print(f'{name}: scored {key} ({len(layout)} layers)', flush=True)
        return key, blocks, calibrate_threshold(blocks[0], settings['target_fpr'])

    rows = []
    for fold, family, test_ids, target_conditions, layouts in tasks:
        arrays[f'fold_{fold}_indices'] = test_ids
        for (method, seed), paths in layouts.items():
            key, blocks, calibration = score(tuple(sorted(paths)))
            for condition in target_conditions:
                row = summarize(name, method, condition, blocks[1][test_ids],
                                blocks[conditions.index(condition) + 2][test_ids],
                                clean_pred[test_ids], attack_pred[condition][test_ids], labels[test_ids], calibration)
                rows.append(dict(fold=fold, source_family=family, layout_seed=seed, score_key=key,
                                 layers=' | '.join(paths), **row))
    np.savez_compressed(output / f'{name}_scores.npz', **arrays)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_csrd_paper_layer_selection.yaml')
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    config = load_config(args.config)
    names = args.models or list(config['baseline_runs'])
    config['run_models'] = names
    config['checkpoint_dir'] = 'checkpoints/classifiers/mstar'
    output = create_run(config, 'mstar-csrd-paper-layer-selection')
    print(f'RUN_DIR={output}', flush=True)
    rows = []
    torch.set_num_threads(2)
    try:
        with threadpool_limits(limits=2):
            for name in names:
                rows.extend(evaluate_model(name, config, output))
                save_json(output / 'metrics.json', rows)
                write_csv(output / 'metrics.csv', rows)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
