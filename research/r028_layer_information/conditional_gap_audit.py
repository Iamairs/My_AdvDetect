"""Measure the extra CSRD gap evidence at comparable I and fixed reference class."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict

import numpy as np

from ig_fusion import (alarms, area, create_run, finish_run, load_config, resolve_path,
                       same_fpr_rule, save_json, sha256_file, write_rows)

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_conditional_gap_audit.yaml'
METHODS = ('I', 'G', 'S')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    import json
    return json.loads(path.read_text(encoding='utf-8'))


def nearest(ids, values, scenes, query_i, query_scene, tolerance):
    eligible = ids[scenes[ids] != query_scene]
    if not len(eligible):
        return None
    distances = np.abs(np.log(values[eligible]) - np.log(query_i))
    nearest_id = int(eligible[np.lexsort((eligible, distances))[0]])
    a, b = sorted((query_i, values[nearest_id]))
    return nearest_id if b / a <= 1 + tolerance else None


def normal_scores(model, score_run, natural):
    path = score_run / f'{model}_scores.npz'
    with np.load(path, allow_pickle=False) as old:
        labels, scenes = old['labels'], old['scenes']
        correct = labels == old['normal_pred']
        scores = {m: old[f'{old_name}_normal'].copy() for m, old_name in
                  zip(METHODS, ('independent', 'constraint_gap', 'shared'), strict=True)}
        np.testing.assert_array_equal(sorted(int(r['id']) for r in natural), np.flatnonzero(~correct))
        paths = {}
        for row in natural:
            index = int(row['id'])
            assert row['scene'] == scenes[index]
            paths[index] = row['path']
            for m in METHODS:
                np.testing.assert_allclose(scores[m][index], float(row[f'wrong_{m}']), rtol=0, atol=1e-12)
                scores[m][index] = float(row[f'true_{m}'])
        success = {key[:-8]: old[key] for key in old.files if key.endswith('_success')}
    np.testing.assert_allclose(scores['I'] + scores['G'], scores['S'], rtol=0, atol=2e-5)
    return labels, scenes, correct, scores, success, paths


def build_pairs(row, model, attack, target_ids, labels, scenes, normal, correct, options, paths):
    anchor = int(row['id'])
    pools = target_ids[labels[anchor]]
    found = {}
    for name in ('high_I', 'wrong'):
        # Nearest candidate is independent of tolerance and is reused for sensitivity analysis.
        found[name] = nearest(pools[name], normal['I'], scenes, attack['I'], scenes[anchor],
                              max(options['relative_tolerances']))
    pairs = []
    for tolerance in options['relative_tolerances']:
        matches = {}
        for name, candidate in found.items():
            if candidate is None:
                continue
            relative = max(attack['I'], normal['I'][candidate]) / min(attack['I'], normal['I'][candidate]) - 1
            if relative > tolerance + 1e-14:
                continue
            matches[name] = (candidate, relative)
        triple = False
        if len(matches) == 2:
            high, wrong = [matches[k][0] for k in ('high_I', 'wrong')]
            values = [attack['I'], normal['I'][high], normal['I'][wrong]]
            triple = max(values) / min(values) <= 1 + tolerance and scenes[high] != scenes[wrong]
        for name, (index, relative) in matches.items():
            assert anchor != index and scenes[anchor] != scenes[index] and labels[anchor] == labels[index]
            assert bool(correct[index]) == (name == 'high_I')
            pairs.append(dict(model=model, condition=row['condition'], id=anchor, path=row['path'], true_class=row['true_class'],
                              attack_scene=str(scenes[anchor]), control=name, tolerance=tolerance, triple=int(triple),
                              control_id=index, control_scene=str(scenes[index]), control_path=paths[index],
                              attack_I=attack['I'], attack_G=attack['G'], control_I=normal['I'][index],
                              control_G=normal['G'][index], relative_I_gap=relative, delta_G=attack['G'] - normal['G'][index]))
    return pairs


def analyze(model, attacks, naturals, score_run, options, identities, classes):
    labels, scenes, correct, normal, success, paths = normal_scores(model, score_run, naturals)
    assert [r['path'] for r in identities] and len(identities) == len(labels)
    for index, row in enumerate(identities):
        assert index == row['id'] and labels[index] == row['label'] and scenes[index] == row['scene']
    paths.update({i: r['path'] for i, r in enumerate(identities)})
    if normal['I'].min() <= 0:
        raise ValueError('I must be strictly positive for logarithmic matching')
    targets = {}
    cut_rows = []
    for class_id in np.unique(labels):
        cls = labels == class_id
        cutoff = float(np.quantile(normal['I'][cls & correct], options['high_I_quantile']))
        targets[class_id] = dict(high_I=np.flatnonzero(cls & correct & (normal['I'] >= cutoff)),
                                 wrong=np.flatnonzero(cls & ~correct))
        cut_rows.append(dict(model=model, true_class=classes[int(class_id)], high_I_cutoff=cutoff,
                             high_I_count=len(targets[class_id]['high_I']), wrong_count=len(targets[class_id]['wrong'])))
    boundaries = {m: same_fpr_rule(normal[m], options['target_fpr']) for m in METHODS}
    alarm_normal = {m: alarms(normal[m], *boundaries[m][:2]) for m in METHODS}
    for m, values in alarm_normal.items():
        np.testing.assert_allclose(values.sum(), boundaries[m][2], rtol=0, atol=1e-10)
    normal_alerts = [dict(model=model, id=i, path=paths[i], true_class=classes[int(labels[i])], scene=str(scenes[i]),
                          normal_misclassified=int(not correct[i]), **{m: float(normal[m][i]) for m in METHODS},
                          **{f'{m}_hit': float(alarm_normal[m][i]) for m in METHODS}) for i in range(len(labels))]
    alerts, matched, condition_rows = [], [], []
    for condition in options['conditions']:
        subset = [r for r in attacks if r['condition'] == condition]
        ids = np.array([int(r['id']) for r in subset])
        np.testing.assert_array_equal(ids, np.flatnonzero(success[condition]))
        for m in METHODS:
            np.testing.assert_allclose([float(r[f'A_{m}']) for r in subset], normal[m][ids], rtol=0, atol=1e-12)
        changed = {m: np.array([float(r[f'C_{m}']) for r in subset]) for m in METHODS}
        np.testing.assert_allclose(changed['I'] + changed['G'], changed['S'], rtol=0, atol=2e-5)
        hits = {m: alarms(changed[m], *boundaries[m][:2]) for m in METHODS}
        for m in METHODS:
            bound, fraction, budget, _ = boundaries[m]
            condition_rows.append(dict(model=model, condition=condition, method=m, n_success=len(ids),
                                       normal_count=len(labels), normal_false_pos_expected=budget,
                                       natural_wrong_false_pos=float(alarm_normal[m][~correct].sum()),
                                       threshold=bound, tie_fraction=fraction, n_hit=float(hits[m].sum()),
                                       tpr=float(hits[m].mean()), auroc=area(normal[m], changed[m])))
        for k, row in enumerate(subset):
            attack = {m: float(changed[m][k]) for m in METHODS}
            idx = ids[k]
            assert paths[idx] == row['path'] and scenes[idx] == row['scene'] and classes[labels[idx]] == row['true_class']
            delta = hits['S'][k] - hits['I'][k]
            group = 'rescued' if delta > 0 else 'lost' if delta < 0 else 'both_hit' if hits['I'][k] else 'both_missed'
            alerts.append(dict(model=model, condition=condition, id=int(idx), path=row['path'], scene=row['scene'],
                               true_class=row['true_class'], wrong_prediction=row['wrong_class'], group=group,
                               **attack, **{f'{m}_hit': float(hits[m][k]) for m in METHODS},
                               **{f'{m}_margin': attack[m] - boundaries[m][0] for m in METHODS}))
            pairs = build_pairs(row, model, attack, targets, labels, scenes, normal, correct, options, paths)
            matched.extend(dict(**r, alert_group=group, I_hit=float(hits['I'][k])) for r in pairs)
    return alerts, matched, condition_rows, normal_alerts, cut_rows


def match_summary(matched, alerts):
    groups = defaultdict(list)
    denominators = Counter()
    for row in alerts:
        for cond in ('all', row['condition']):
            denominators[row['model'], cond, 'all'] += 1
            if row['I_hit'] == 0:
                denominators[row['model'], cond, 'I_missed'] += 1
    for row in matched:
        for cond in ('all', row['condition']):
            for subset in ['all', *(['I_missed'] if row['I_hit'] == 0 else [])]:
                groups[row['model'], cond, row['control'], row['tolerance'], 'pair', subset].append(row)
                if row['triple']:
                    groups[row['model'], cond, row['control'], row['tolerance'], 'triple', subset].append(row)
    out = []
    for (model, cond, control, tolerance, scope, subset), items in groups.items():
        gap = np.array([r['delta_G'] for r in items])
        i_gap = np.array([r['attack_I'] - r['control_I'] for r in items])
        relative = [r['relative_I_gap'] for r in items]
        counts = Counter(r['control_id'] for r in items)
        wins = (gap > 0) + .5 * (gap == 0)
        inverse_reuse = [1 / counts[r['control_id']] for r in items]
        out.append(dict(model=model, condition=cond, control=control, tolerance=tolerance, scope=scope, subset=subset,
                        matched=len(items), eligible=denominators[model, cond, subset], unique_attack_originals=len({r['id'] for r in items}),
                        unique_controls=len(counts), max_control_reuse=max(counts.values()),
                        median_relative_I_gap=float(np.median(relative)), max_relative_I_gap=max(relative),
                        I_pair_win=float(np.mean((i_gap > 0) + .5 * (i_gap == 0))),
                        median_delta_G=float(np.median(gap)), mean_delta_G=float(gap.mean()),
                        G_pair_win=float(wins.mean()),
                        G_win_equal_control_weight=float(np.average(wins, weights=inverse_reuse))))
    return out


def turnover(alerts, normal=False):
    groups = defaultdict(list)
    for row in alerts:
        if normal:
            selected = ['all', 'natural_wrong' if row['normal_misclassified'] else 'normal_correct']
        else:
            selected = ['all', row['condition']]
        for subset in selected:
            groups[row['model'], subset].append(row)
    out = []
    for (model, condition), rows in groups.items():
        changed = [r['S_hit'] - r['I_hit'] for r in rows]
        rescued = [r for r, d in zip(rows, changed, strict=True) if d > 0]
        lost = [r for r, d in zip(rows, changed, strict=True) if d < 0]
        out.append(dict(model=model, condition=condition, n=len(rows),
                        rescued=sum(max(d, 0) for d in changed), lost=sum(max(-d, 0) for d in changed),
                        rescued_originals=len({r['id'] for r in rescued}), lost_originals=len({r['id'] for r in lost}),
                        rescued_G_hits=sum(r['G_hit'] for r in rescued), lost_G_hits=sum(r['G_hit'] for r in lost),
                        I_hits=sum(r['I_hit'] for r in rows), S_hits=sum(r['S_hit'] for r in rows),
                        G_hits=sum(r['G_hit'] for r in rows),
                        rescued_median_I_margin=float(np.median([r['I_margin'] for r in rescued])) if rescued and not normal else '',
                        lost_median_I_margin=float(np.median([r['I_margin'] for r in lost])) if lost and not normal else ''))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    config = load_config(parser.parse_args().config)
    options = config['conditional_gap']
    four_cell = resolve_path(options['four_cell_run'])
    source = resolve_path(options['normal_score_run'])
    source_config = load_config(source / 'config.yaml')
    identities_path = resolve_path(source_config['spaced_blocks']['three_block_run']) / 'identities.json'
    identities = read_json(identities_path)['test']
    assert read_json(four_cell / 'verification.json')['status'] == 'passed'
    assert read_json(four_cell / 'table_verification.json')['status'] == 'passed'
    hashes = {p.name: sha256_file(p) for p in (four_cell/'samples.csv', four_cell/'normal_misclassified.csv', identities_path)}
    expected = {r['model']: r['score_source_sha256'] for r in read_json(four_cell/'verification.json')['models']}
    outputs = {k: [] for k in ('attack_alarms', 'matched_pairs', 'operating_points', 'normal_alarms', 'normal_candidate_counts')}
    output = create_run(config, 'mstar-csrd-conditional-gap-audit')
    print(f'RUN_DIR={output}', flush=True)
    try:
        attacks = read_csv(four_cell / 'samples.csv')
        natural = read_csv(four_cell / 'normal_misclassified.csv')
        for model in options['models']:
            path = source / f'{model}_scores.npz'
            hashes[path.name] = sha256_file(path)
            assert hashes[path.name] == expected[model]
            classes = read_json(source / f'{model}_audit.json')['inputs']['classes']
            results = analyze(model, [r for r in attacks if r['model'] == model], [r for r in natural if r['model'] == model],
                              source, options, identities, classes)
            for destination, rows in zip(outputs.values(), results, strict=True):
                destination.extend(rows)
            print(f'{model}: {len(results[0])} attacks, {len(results[1])} matched rows across tolerances', flush=True)
        outputs['matched_summary'] = match_summary(outputs['matched_pairs'], outputs['attack_alarms'])
        outputs['attack_turnover'] = turnover(outputs['attack_alarms'])
        outputs['normal_turnover'] = turnover(outputs['normal_alarms'], normal=True)
        for filename, rows in outputs.items():
            write_rows(output / f'{filename}.csv', rows)
        save_json(output / 'verification.json', dict(status='passed', source_sha256=hashes, row_counts={k: len(v) for k,v in outputs.items()},
            checks=['archive binding and all A cells reproduced', 'same class and different scene',
                    'I and G score decomposition', 'equal normal budget for all methods']))
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'evaluation_complete')


if __name__ == '__main__':
    main()
