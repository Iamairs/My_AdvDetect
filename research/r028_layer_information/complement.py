"""Measure CSRD rescues and regressions while matching the feature budget."""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits
import torch

from extract import load_config, read_json, resolve_path
from compare import Bank, calibrate_threshold, fit_scores, fit_transform, prior_run, summarize, transform, write_csv
from probe import shuffled_grid
from sensitive_layers_report import intervals


def designs(anchors, fixed, options):
    budget, original = options['controlled_budget'], options['reference_budget']
    if budget % 6 or original % 3:
        raise ValueError('The feature budgets must divide evenly across the requested layers')

    def split(names, total):
        return tuple(('gap', anchors[name], total // len(names)) for name in names)

    joint = split(('early', 'middle', 'late'), budget)
    return {
        'early_60': split(('early',), budget),
        'middle_60': split(('middle',), budget),
        'late_60': split(('late',), budget),
        'early_middle_60': split(('early', 'middle'), budget),
        'early_late_60': split(('early', 'late'), budget),
        'middle_late_60': split(('middle', 'late'), budget),
        'joint_60': joint,
        'independent_60': joint,
        'ordered_grid_60': (('grid', anchors['early'], budget // 3), *joint[1:]),
        'shuffled_grid_60': (('shuffled_grid', anchors['early'], budget // 3), *joint[1:]),
        'fixed_96': tuple(('gap', layer, original // 3) for layer in fixed),
        'late_96': split(('late',), original),
        'joint_96': split(('early', 'middle', 'late'), original),
    }


def alarm_at(normal, positive, fpr):
    truth = np.repeat([0, 1], [len(normal), len(positive)])
    false_alarm, _, cutoff = roc_curve(truth, np.r_[normal, positive], drop_intermediate=False)
    return cutoff[false_alarm <= fpr][-1]


def comparison_pairs():
    return (
        ('early_late_60', 'late_60'), ('early_late_60', 'early_60'),
        ('middle_late_60', 'late_60'), ('middle_late_60', 'middle_60'),
        ('early_middle_60', 'early_60'), ('early_middle_60', 'middle_60'),
        ('joint_60', 'late_60'), ('joint_60', 'early_late_60'), ('joint_60', 'middle_late_60'),
        ('joint_60', 'early_middle_60'), ('independent_60', 'joint_60'),
        ('ordered_grid_60', 'joint_60'), ('ordered_grid_60', 'shuffled_grid_60'),
        ('joint_96', 'late_96'), ('joint_96', 'fixed_96'),
    )


def paired_counts(base, candidate, eligible):
    rescued = ~base & candidate & eligible
    lost = base & ~candidate & eligible
    return rescued, lost


def score_model(path, name, config, identities):
    layer_info = read_json(path / f'{name}_layers.json')
    options, settings = config['information'], config['detector']
    conditions = tuple(layer_info['conditions'])
    roles = ('calibration', 'test', *conditions)
    methods = designs(layer_info['anchors'], layer_info['fixed'], options)
    records, paired, combined, angle_details = [], [], [], []
    scene = np.array([r['scene'] for r in identities['test']])
    angles = np.array([r['angle'] for r in identities['test']])
    fpr = settings['target_fpr']
    with np.load(path / f'{name}_features.npz', allow_pickle=False) as arrays:
        labels, references = arrays['test_labels'], arrays['references']
        predicted = [arrays[f'{role}_pred'] for role in roles]
        correct = predicted[1] == labels
        eligible = np.stack([correct & (values != labels) for values in predicted[2:]])
        offsets = np.cumsum([len(x) for x in predicted])[:-1]
        packed_pred = np.concatenate(predicted)

        def read_features(role, kind, layer):
            if kind == 'shuffled_grid':
                data = arrays[f'{role}__grid__{layer}']
                salt = {'train': 1, 'calibration': 3}.get(role, 2)
                return shuffled_grid(data, options['seed'] + salt, options['spatial_grid'])
            return arrays[f'{role}__{kind}__{layer}']

        @lru_cache(maxsize=None)
        def coordinates(tap):
            kind, layer, width = tap
            raw = read_features('train', kind, layer)
            fit = fit_transform(torch.from_numpy(raw), width)
            if fit['std'].numel() != width:
                raise ValueError(f'{layer} has fewer than the required {width} components')
            bank = transform(torch.from_numpy(raw), fit).numpy()[references]
            query = np.concatenate([transform(torch.from_numpy(read_features(role, kind, layer)), fit).numpy()
                                    for role in roles])
            return bank, query

        @lru_cache(maxsize=None)
        def score(layout):
            banks, queries = zip(*(coordinates(tap) for tap in layout), strict=True)
            bank = Bank.fit(np.concatenate(banks, axis=-1), settings['eta'], settings['gap_limit'],
                            prior_run.CertifiedSimplexQP)
            values, _ = fit_scores(bank, np.concatenate(queries, axis=-1), packed_pred,
                                   layout[0][-1], config['solver_batch_size'], rescore=False)
            return values['value']

        archive = dict(labels=labels, predictions=np.stack(predicted[1:]), eligible=eligible)
        alarm, normal, normal_frozen = {}, {}, {}
        for method, layout in methods.items():
            if method == 'independent_60':
                values = np.mean([score((layer,)) for layer in layout], axis=0)
                if np.min(score(layout) - values) < -5 * settings['gap_limit']:
                    raise ValueError('Independent optimum exceeds the common-fit lower bound')
            else:
                values = score(layout)
            calibration, clean, *adv = np.split(values, offsets)
            rule = calibrate_threshold(calibration, fpr)
            clean_alarm = clean > rule['threshold']
            normal_frozen[method] = clean_alarm
            marks, negatives = [], []
            for i, (condition, attacked) in enumerate(zip(conditions, adv, strict=True)):
                threshold = alarm_at(clean, attacked[eligible[i]], fpr)
                marked = attacked >= threshold
                standard = summarize(name, method, condition, clean, attacked, predicted[1],
                                     predicted[i + 2], labels, rule)
                records.append(dict(**standard, layers=' | '.join(tap[1] for tap in layout),
                                    total_width=sum(tap[-1] for tap in layout),
                                    aligned_tpr=float(marked[eligible[i]].mean()),
                                    aligned_fpr=float(np.mean(clean >= threshold))))
                marks.append(marked)
                negatives.append(clean >= threshold)
            alarm[method], normal[method] = np.stack(marks), np.stack(negatives)
            archive[f'{method}_calibration'] = calibration
            archive[f'{method}_scores'] = np.stack([clean, *adv])
            archive[f'{method}_matched_alarm'] = alarm[method]
            archive[f'{method}_normal_alarm'] = normal[method]
            archive[f'{method}_frozen_normal'] = clean_alarm
        for candidate, base in comparison_pairs():
            rescued, lost = paired_counts(alarm[base], alarm[candidate], eligible)
            difference = rescued.astype(float) - lost
            lo, hi = intervals(difference, eligible, scene, options['bootstrap_repeats'], options['seed'])
            combined.append(dict(model=name, candidate=candidate, base=base, rescued=int(rescued.sum()),
                                 lost=int(lost.sum()), n=int(eligible.sum()),
                                 delta=np.mean(difference.sum(1) / eligible.sum(1)), lo=lo, hi=hi,
                                 frozen_fpr_base=normal_frozen[base].mean(),
                                 frozen_fpr_candidate=normal_frozen[candidate].mean()))
            for i, condition in enumerate(conditions):
                fp_added = ~normal[base][i] & normal[candidate][i]
                fp_removed = normal[base][i] & ~normal[candidate][i]
                paired.append(dict(
                    model=name, condition=condition, candidate=candidate, base=base,
                    n=int(eligible[i].sum()), rescued=int(rescued[i].sum()), lost=int(lost[i].sum()),
                    missed_before=int((~alarm[base][i] & eligible[i]).sum()),
                    still_missed=int((~alarm[base][i] & ~alarm[candidate][i] & eligible[i]).sum()),
                    normal_fp_added=int(fp_added.sum()), normal_fp_removed=int(fp_removed.sum()),
                ))
            if (candidate, base) in (('joint_60', 'late_60'), ('ordered_grid_60', 'shuffled_grid_60')):
                for start in range(0, 360, 45):
                    group = (angles >= start) & (angles < start + 45)
                    angle_details.append(dict(model=name, candidate=candidate, base=base, start=start,
                                              n=int(eligible[:, group].sum()), rescued=int(rescued[:, group].sum()),
                                              lost=int(lost[:, group].sum())))
    np.savez_compressed(path / f'{name}_detection_scores.npz', **archive)
    return records, paired, combined, angle_details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    path = resolve_path(args.run)
    config = load_config(path / 'config.yaml')
    identities = read_json(path / 'identities.json')
    filenames = ('detection_metrics.csv', 'paired_counts.csv', 'paired_summary.csv', 'paired_by_azimuth.csv')
    results = [[] for _ in filenames]
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for name in config['run_models']:
            rows = score_model(path, name, config, identities)
            for key, collection, additions in zip(filenames, results, rows, strict=True):
                collection.extend(additions)
                write_csv(path / key, collection)
            print(f'{name}: {len(rows[0])} detection conditions, {len(rows[1])} paired comparisons', flush=True)


if __name__ == '__main__':
    main()
