"""Audit saved sample-level comparisons and render figures for the study."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from extract import load_config, read_json, resolve_path
from compare import write_csv


MODELS = {'resnet18': 'ResNet18', 'mobilenet_v1': 'MobileNetV1', 'vit_tiny_patch16': 'ViT-Tiny',
          'swin_t': 'Swin-T', 'vgg19': 'VGG19'}


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def linear_cka(first, second):
    a, b = (x.astype(np.float64) - x.mean(0, dtype=np.float64) for x in (first, second))
    cross = np.linalg.norm(a.T @ b, 'fro') ** 2
    return cross / (np.linalg.norm(a.T @ a, 'fro') * np.linalg.norm(b.T @ b, 'fro'))


def audit_pose(run, config):
    measurements = read_csv(run / 'pose_ablation_metrics.csv')
    comparisons = read_csv(run / 'pose_ablation_deltas.csv')
    target_alpha = config['detector']['target_fpr']
    for name in config['run_models']:
        with np.load(run / f'{name}_pose_ablation.npz', allow_pickle=False) as archive:
            eligible = archive['eligible']
            for row in (r for r in measurements if r['model'] == name):
                method = row['method']
                clean, *altered = archive[f'{method}_scores']
                masks = archive[f'{method}_alarm']
                for i, alt in enumerate(altered):
                    truth = np.repeat([0, 1], [len(clean), eligible[i].sum()])
                    fpr, _, cutoff = roc_curve(truth, np.r_[clean, alt[eligible[i]]], drop_intermediate=False)
                    np.testing.assert_array_equal(masks[i], alt >= cutoff[fpr <= target_alpha][-1])
                np.testing.assert_allclose(np.mean((masks & eligible).sum(1) / eligible.sum(1)),
                                           float(row['aligned_tpr']), atol=1e-12, rtol=0)
            directed = archive['without_pose_alarm']
            effects = []
            for row in (r for r in comparisons if r['model'] == name and r['reference'] != 'mean_of_three'):
                random = archive[f'{row["reference"]}_alarm']
                gain = (directed & ~random) & eligible
                loss = (~directed & random) & eligible
                assert int(row['rescued']) == gain.sum() and int(row['lost']) == loss.sum()
                effect = np.mean((gain.sum(1) - loss.sum(1)) / eligible.sum(1))
                np.testing.assert_allclose(effect, float(row['effect']), rtol=0, atol=1e-12)
                effects.append(effect)
            aggregate = next(r for r in comparisons if r['model'] == name and r['reference'] == 'mean_of_three')
            np.testing.assert_allclose(np.mean(effects), float(aggregate['effect']), rtol=0, atol=1e-12)
    return len(measurements)


def audit(run, config, probe, metrics, paired):
    identities = read_json(run / 'identities.json')
    angles = identities['test']
    angle_values = np.array([r['angle'] for r in angles])
    changes, cka, overlap = [], [], []
    assert len({r['scene'] for r in identities['test']}) == 470
    for model in config['run_models']:
        taps = read_json(run / f'{model}_layers.json')
        conditions = taps['conditions']
        role_index = {key: i for i, key in enumerate(conditions)}
        with (np.load(run / f'{model}_features.npz', allow_pickle=False) as raw,
              np.load(run / f'{model}_detection_scores.npz', allow_pickle=False) as detection,
              np.load(run / f'{model}_probe_predictions.npz', allow_pickle=False) as readout):
            labels, active = detection['labels'], detection['eligible']
            predict = detection['predictions']
            np.testing.assert_array_equal(labels, [r['label'] for r in angles])
            np.testing.assert_array_equal(active, (predict[0] == labels) & (predict[1:] != labels))
            for row in (x for x in probe if x['model'] == model and x['anchor']):
                key = f'{row["anchor"]}__{row["representation"]}__{row["protocol"]}'
                errors, cls = readout[f'{key}__angle_error'], readout[f'{key}__classification']
                assert len(errors) == len(cls) == len(angle_values)
                np.testing.assert_allclose([errors.mean(), balanced_accuracy_score(labels, cls)],
                                           [float(row[k]) for k in ('angle_mae', 'class_balanced')], atol=1e-12)
            for row in (x for x in metrics if x['model'] == model):
                method, condition = row['method'], row['attack']
                i = role_index[condition]
                packed = detection[f'{method}_scores']
                clean, adv = packed[0], packed[i + 1]
                pos, correct = adv[active[i]], predict[0] == labels
                truth = np.repeat([0, 1], [len(clean), len(pos)])
                fpr, _, thresholds = roc_curve(truth, np.r_[clean, pos], drop_intermediate=False)
                tau = thresholds[fpr <= float(row['target_fpr'])][-1]
                normal_alarm, alarm = clean >= tau, adv >= tau
                np.testing.assert_array_equal(normal_alarm, detection[f'{method}_normal_alarm'][i])
                np.testing.assert_array_equal(alarm, detection[f'{method}_matched_alarm'][i])
                reported = [float(row[key]) for key in ('aligned_fpr', 'aligned_tpr', 'auroc_paper_protocol')]
                auc = roc_auc_score(np.repeat([0, 1], [int(correct.sum()), len(pos)]),
                                    np.r_[clean[correct], pos])
                np.testing.assert_allclose(reported, [normal_alarm.mean(), alarm[active[i]].mean(), auc],
                                           atol=1e-12, rtol=0)
            for row in (x for x in paired if x['model'] == model):
                candidate, base = row['candidate'], row['base']
                i = role_index[row['condition']]
                was, now = [detection[f'{key}_matched_alarm'][i] for key in (base, candidate)]
                was_neg, now_neg = [detection[f'{key}_normal_alarm'][i] for key in (base, candidate)]
                gain, loss = (~was & now) & active[i], (was & ~now) & active[i]
                observed = dict(rescued=gain.sum(), lost=loss.sum(), n=active[i].sum(),
                                missed_before=(~was & active[i]).sum(), still_missed=(~was & ~now & active[i]).sum(),
                                normal_fp_added=(~was_neg & now_neg).sum(),
                                normal_fp_removed=(was_neg & ~now_neg).sum())
                if any(int(row[key]) != value for key, value in observed.items()):
                    raise ValueError('Paired decision counts changed')
                if (candidate, base) in [('early_late_60', 'late_60'), ('joint_60', 'late_60'),
                                          ('ordered_grid_60', 'shuffled_grid_60')]:
                    for indices, event in ((np.flatnonzero(gain), 'rescued'), (np.flatnonzero(loss), 'lost')):
                        changes.extend(dict(model=model, condition=row['condition'], base=base,
                                            candidate=candidate, event=event, sample_id=int(j),
                                            path=angles[j]['path'], label=labels[j], predicted=predict[i + 1, j],
                                            aspect=angle_values[j]) for j in indices)
            for anchor1, anchor2 in combinations(taps['anchors'], 2):
                x, y = [raw[f'test__gap__{taps["anchors"][point]}'] for point in (anchor1, anchor2)]
                cka.append(dict(model=model, first=anchor1, second=anchor2, cka=linear_cka(x, y)))
            for i, condition in enumerate(conditions):
                a, b = [detection[f'{key}_matched_alarm'][i] for key in ('early_60', 'late_60')]
                a_fp, b_fp = [detection[f'{key}_normal_alarm'][i] for key in ('early_60', 'late_60')]
                overlap.append(dict(model=model, condition=condition, n=int(active[i].sum()),
                                    early_only=int((a & ~b & active[i]).sum()),
                                    late_only=int((~a & b & active[i]).sum()),
                                    both=int((a & b & active[i]).sum()), or_fpr=(a_fp | b_fp).mean()))
    write_csv(run / 'sample_transitions.csv', changes)
    write_csv(run / 'anchor_cka.csv', cka)
    write_csv(run / 'single_overlap.csv', overlap)


def draw_probes(run, rows, names):
    fig, panels = plt.subplots(2, len(names), figsize=(15, 5.5), sharey='row', layout='constrained')
    views = (('gap_native', 'GAP native', '#94a3b8', 'o'), ('gap_pca32', 'GAP PCA32', '#1d4ed8', 'o'),
             ('grid_pca32', 'Spatial grid PCA32', '#c2410c', 's'))
    for i, name in enumerate(names):
        current = [r for r in rows if r['model'] == name and r['protocol'] == '17_to_15']
        count = max(int(r['position']) for r in current)
        panels[0, i].set_title(MODELS[name], loc='left', fontweight='bold')
        for rep, label, color, mark in views:
            chosen = sorted((r for r in current if r['representation'] == rep), key=lambda x: int(x['position']))
            pos = [(int(r['position']) - 1) / (count - 1) for r in chosen]
            for j, metric in enumerate(('class_balanced', 'angle_mae')):
                y = [float(r[metric]) for r in chosen]
                panels[j, i].plot(pos, y, color=color, marker=mark, lw=1.6, ms=3.6, label=label)
        for ax in panels[:, i]:
            ax.set_xticks([0, .5, 1], ['Early', 'Middle', 'Late'])
            ax.grid(axis='y', alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
    panels[0, 0].set_ylabel('Balanced class accuracy')
    panels[1, 0].set_ylabel('Azimuth MAE (degrees)')
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(run / 'depth_probes.png', dpi=220, facecolor='white')
    plt.close(fig)


def draw_pairs(run, summary, names):
    panels = (('early_late_60', 'late_60', 'Early + late vs late only'),
              ('ordered_grid_60', 'shuffled_grid_60', 'Ordered grid vs shuffled grid'))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True, layout='constrained')
    for ax, (candidate, base, title) in zip(axes, panels, strict=True):
        rows = {r['model']: r for r in summary if (r['candidate'], r['base']) == (candidate, base)}
        gain = [100 * int(rows[name]['rescued']) / int(rows[name]['n']) for name in names]
        loss = [-100 * int(rows[name]['lost']) / int(rows[name]['n']) for name in names]
        ax.barh(np.arange(len(names)), gain, color='#087f8c', label='Rescued')
        ax.barh(np.arange(len(names)), loss, color='#d97757', label='Newly missed')
        ax.axvline(0, color='#334155', lw=.8)
        ax.set_yticks(np.arange(len(names)), [MODELS[name] for name in names])
        ax.set_title(title, loc='left')
        ax.set_xlabel('Share of successful samples (%)')
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right', 'left']].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2, frameon=False)
    fig.savefig(run / 'paired_detections.png', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    probe, metrics, paired, summary = [read_csv(run / name) for name in
                                       ('probe_metrics.csv', 'detection_metrics.csv', 'paired_counts.csv',
                                        'paired_summary.csv')]
    with threadpool_limits(limits=2):
        audit(run, config, probe, metrics, paired)
        pose_rows = audit_pose(run, config)
    draw_probes(run, probe, config['run_models'])
    draw_pairs(run, summary, config['run_models'])
    print(f'Audited anchor probes, {len(metrics)} detection rows, {len(paired)} pairs and {pose_rows} pose variants',
          flush=True)


if __name__ == '__main__':
    main()
