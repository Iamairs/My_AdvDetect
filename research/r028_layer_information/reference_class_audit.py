"""Score frozen CSRD features in the four input/reference-class combinations."""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluate_six_attacks import create_run, finish_run, frozen_detector, load_config, read_json, resolve_path, save_json, sha256_file, write_rows
from mechanism_audit import qp


DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_reference_class_audit.yaml'
SCORES = ('I', 'G', 'S', 'layer1', 'layer2', 'layer3')
CELLS = ('A', 'B', 'C', 'D')
EFFECTS = ('input_true', 'input_wrong', 'switch_clean', 'switch_changed', 'interaction',
           'total', 'input_average', 'switch_average')


def contrasts(cells):
    a, b, c, d = cells
    true, wrong, clean, changed = c - a, d - b, b - a, d - c
    return dict(zip(EFFECTS, (true, wrong, clean, changed, changed - clean, d - a,
                              (true + wrong) / 2, (clean + changed) / 2), strict=True))


def run_model(model, config, settings):
    source = resolve_path(settings['source_run'])
    feature_run = resolve_path(config['spaced_blocks']['feature_run'])
    spatial_run = resolve_path(config['spaced_blocks']['three_block_run'])
    anchor_run = resolve_path(config['mechanism']['frozen_run'])
    audit = read_json(source / f'{model}_audit.json')
    inputs = read_json(feature_run / f'{model}_inputs.json')
    assert audit['inputs'] == inputs
    layers = read_json(anchor_run / f'{model}_choices.json')['picks']['cka_mid']
    assert layers == audit['layers']
    assert settings['conditions'] == inputs['conditions']
    classes = inputs['classes']
    grid_info = load_config(spatial_run / 'config.yaml')['information']
    identities = read_json(spatial_run / 'identities.json')['test']
    scores_path = source / f'{model}_scores.npz'
    with (np.load(feature_run / f'{model}_features.npz', allow_pickle=False) as pooled,
          np.load(spatial_run / f'{model}_features.npz', allow_pickle=False) as grids,
          np.load(scores_path, allow_pickle=False) as old):
        encode, _, _ = frozen_detector(config, grid_info, layers, pooled, grids)
        roles = ['train', 'normal', *settings['conditions']]
        grid_roles = ['train', 'test', *settings['conditions']]
        points = {role: encode([pooled[f'{role}__{layer}'] for layer in layers],
                               grids[f'{grid_role}__grid__{layers[0]}'])
                  for role, grid_role in zip(roles, grid_roles, strict=True)}
        labels, scenes, refs = pooled['test_y'], pooled['scenes'], pooled['refs']
        np.testing.assert_array_equal(labels, old['labels'])
        np.testing.assert_array_equal(labels, [r['label'] for r in identities])
        np.testing.assert_array_equal(scenes, old['scenes'])
        np.testing.assert_array_equal(scenes, [r['scene'] for r in identities])
        np.testing.assert_array_equal(refs, old['reference_ids'])
        np.testing.assert_array_equal(pooled['train_y'][refs], np.broadcast_to(np.arange(len(classes))[:, None], refs.shape))
        predictions = {r: pooled[f'{r}__prediction'] for r in roles[1:]}
        for role, pred in predictions.items():
            np.testing.assert_array_equal(pred, old[f'{role}_pred'])
        success = {r: (predictions['normal'] == labels) & (predictions[r] != labels) for r in settings['conditions']}
        for role, mask in success.items():
            np.testing.assert_array_equal(mask, old[f'{role}_success'])
        references = points['train'][refs]

        # Jobs use indices into a single fixed feature matrix per role. Unique image/class
        # pairs are scored once, even when several conditions induce the same class.
        ids = np.arange(len(labels))
        jobs = {'normal': [(ids, labels), (ids, predictions['normal'])]}
        for role, mask in success.items():
            jobs['normal'].append((ids[mask], predictions[role][mask]))
            jobs[role] = [(ids, predictions[role]), (ids[mask], labels[mask])]
        queries, job_ids = {}, {}
        for role, items in jobs.items():
            flat = np.concatenate([idx * len(classes) + target for idx, target in items])
            job_ids[role] = np.unique(flat)
            queries[role] = points[role][job_ids[role] // len(classes)]
        packed = np.concatenate(list(queries.values()))
        target = np.concatenate(list(job_ids.values())) % len(classes)
        shared, _ = qp(references, packed, target, config)
        pieces = []
        for layer in range(3):
            span = slice(32 * layer, 32 * (layer + 1))
            values, _ = qp(references[:, :, span], packed[:, span], target, config)
            pieces.append(values)
        independent = np.mean(pieces, axis=0)
        gap = shared - independent
        if gap.min() < -2 * config['detector']['gap_limit']:
            raise ValueError('Shared cost is below independent cost beyond solver tolerance')
        packed_scores = np.column_stack([independent, np.maximum(gap, 0), shared, *pieces])
        scores = dict(zip(queries, np.split(packed_scores, np.cumsum([len(v) for v in queries.values()])[:-1]), strict=True))

        def lookup(role, idx, target_class):
            keys = idx * len(classes) + target_class
            pos = np.searchsorted(job_ids[role], keys)
            np.testing.assert_array_equal(job_ids[role][pos], keys)
            return scores[role][pos]

        replay_error = 0.
        for role in predictions:
            current = lookup(role, ids, predictions[role])[:, :3]
            archived = np.column_stack([old[f'{m}_{role}'] for m in ('independent', 'constraint_gap', 'shared')])
            np.testing.assert_allclose(current, archived, rtol=0, atol=settings['replay_tolerance'])
            replay_error = max(replay_error, float(np.abs(current - archived).max()))

        groups, samples = {}, []
        for role, mask in success.items():
            idx, y, c = ids[mask], labels[mask], predictions[role][mask]
            cells = np.stack([lookup('normal', idx, y), lookup('normal', idx, c),
                              lookup(role, idx, y), lookup(role, idx, c)])
            diff = contrasts(cells)
            for path in (diff['input_true'] + diff['switch_changed'], diff['switch_clean'] + diff['input_wrong'],
                         diff['input_average'] + diff['switch_average']):
                np.testing.assert_allclose(path, diff['total'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(diff['interaction'], diff['input_wrong'] - diff['input_true'], rtol=0, atol=1e-12)
            groups[role] = (idx, y, c, cells, diff)
            for j, row in enumerate(idx):
                samples.append(dict(model=model, condition=role, id=int(row), path=identities[row]['path'],
                    scene=str(scenes[row]), true_class=classes[y[j]], wrong_class=classes[c[j]],
                    **{f'{label}_{score}': float(cells[i, j, k]) for i, label in enumerate(CELLS) for k, score in enumerate(SCORES)},
                    **{f'{label}_{score}': float(values[j, k]) for label, values in diff.items() for k, score in enumerate(SCORES[:3])}))

        not_correct = predictions['normal'] != labels
        idx, y, c = ids[not_correct], labels[not_correct], predictions['normal'][not_correct]
        a, b = lookup('normal', idx, y), lookup('normal', idx, c)
        natural = [dict(model=model, id=int(row), path=identities[row]['path'], scene=str(scenes[row]),
                        true_class=classes[y[j]], wrong_class=classes[c[j]],
                        **{f'{key}_{score}': float(vals[j, k]) for key, vals in [('true', a), ('wrong', b), ('switch', b-a)]
                           for k, score in enumerate(SCORES[:3])}) for j, row in enumerate(idx)]
        return dict(groups=groups, samples=samples, natural=natural, natural_data=(y, c, a, b), labels=labels, scenes=scenes,
                    metadata=dict(model=model, score_source_sha256=sha256_file(scores_path), max_online_replay_error=replay_error,
                                  cases_scored=len(packed), normal_correct=int((~not_correct).sum()), normal_wrong=len(idx),
                                  layers=layers, inputs=inputs, positive_counts={r: int(v.sum()) for r, v in success.items()}))


def summarize(model, result, settings):
    groups = result['groups']
    _, scene_index = np.unique(result['scenes'], return_inverse=True)
    n_scenes = int(scene_index.max() + 1)
    draws = np.random.default_rng(settings['bootstrap_seed']).integers(n_scenes, size=(settings['bootstrap_repeats'], n_scenes))
    stats, matching, natural_stats = [], [], []
    for name, selected in [*[(r, [r]) for r in groups], ('all_equal_conditions', list(groups))]:
        indices = [groups[r][0] for r in selected]
        den = np.stack([np.bincount(scene_index[idx], minlength=n_scenes) for idx in indices])
        sampled_den = den[:, draws].sum(axis=2)
        for j, score in enumerate(SCORES[:3]):
            values = {key: [groups[r][3][i, :, j] for r in selected] for i, key in enumerate(CELLS)}
            values.update({key: [groups[r][4][key][:, j] for r in selected] for key in EFFECTS})
            for key, arrays in values.items():
                num = np.stack([np.bincount(scene_index[idx], weights=value, minlength=n_scenes)
                                for idx, value in zip(indices, arrays, strict=True)])
                boot = (num[:, draws].sum(axis=2) / sampled_den).mean(axis=0)
                lo, hi = np.quantile(boot, [.025, .975])
                stats.append(dict(model=model, condition=name, score=score, contrast=key,
                                  count=sum(map(len, arrays)), unique_originals=len(np.unique(np.concatenate(indices))),
                                  mean=float((num.sum(axis=1) / den.sum(axis=1)).mean()),
                                  pooled_median=float(np.median(np.concatenate(arrays))),
                                  positive_rate=float(np.mean([(a > 0).mean() for a in arrays])), lo=float(lo), hi=float(hi)))

    y0, c0, a0, b0 = result['natural_data']
    for j, score in enumerate(SCORES[:3]):
        delta = b0[:, j] - a0[:, j]
        natural_stats.append(dict(model=model, score=score, count=len(delta), true_mean=float(a0[:, j].mean()),
                                  predicted_mean=float(b0[:, j].mean()), switch_mean=float(delta.mean()),
                                  switch_median=float(np.median(delta)), switch_positive=float((delta > 0).mean())))
    for role, (_, y, c, _, diff) in groups.items():
        keys = list(zip(y0.tolist(), c0.tolist()))
        counted = Counter(keys)
        strata = [(t, p) for t, p in counted if int(((y == t) & (c == p)).sum()) >= settings['minimum_attack_pairs_per_stratum']]
        included_natural = sum(counted[key] for key in strata)
        included_attack = sum(int(((y == t) & (c == p)).sum()) for t, p in strata)
        if included_natural == 0:
            continue
        for j, score in enumerate(SCORES[:3]):
            clean_delta, attack_ba = 0., 0.
            for t, p in strata:
                nmask, amask = (y0 == t) & (c0 == p), (y == t) & (c == p)
                weight = counted[t, p] / included_natural
                clean_delta += weight * (b0[nmask, j] - a0[nmask, j]).mean()
                attack_ba += weight * diff['switch_clean'][amask, j].mean()
            matching.append(dict(model=model, condition=role, score=score, classes_matched=len(strata),
                                 natural_matched=included_natural, natural_total=len(y0), attack_matched=included_attack,
                                 attack_total=len(y), natural_switch=float(clean_delta),
                                 attack_clean_switch_standardized=float(attack_ba)))
    return stats, natural_stats, matching


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    cfg = load_config(parser.parse_args().config)
    settings = cfg['reference_class_audit']
    source_config = load_config(resolve_path(settings['source_run']) / 'config.yaml')
    output = create_run(cfg, 'mstar-csrd-reference-class-audit')
    print(f'RUN_DIR={output}', flush=True)
    collected = {name: [] for name in ('samples', 'normal_misclassified', 'summary', 'normal_summary', 'class_pair_matched')}
    verification = []
    threads = source_config['selection_rules']['cpu_threads']
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            for model in settings['models']:
                result = run_model(model, source_config, settings)
                verification.append(result['metadata'])
                stats, natural, matched = summarize(model, result, settings)
                collected['samples'].extend(result['samples'])
                collected['normal_misclassified'].extend(result['natural'])
                collected['summary'].extend(stats)
                collected['normal_summary'].extend(natural)
                collected['class_pair_matched'].extend(matched)
                print(f"{model}: {result['metadata']['positive_counts']}, normal wrong {len(result['natural'])}", flush=True)
        for name, rows in collected.items():
            if rows:
                write_rows(output / f'{name}.csv', rows)
        save_json(output / 'verification.json', dict(status='passed', models=verification,
            checks=['normal and attack archived scores reproduced', 'feature labels and scenes bound',
                    'success labels reproduced', 'both causal-order identities and symmetry identity close']))
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete', samples=len(collected['samples']), normal_wrong=len(collected['normal_misclassified']))


if __name__ == '__main__':
    main()
