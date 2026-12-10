"""Trace IG fusion gains and losses to individual samples and score transformations."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from PIL import Image

from ig_fusion import (MODELS, alarms, area, create_run, finish_run, load_config, map_values,
                       resolve_path, same_fpr_rule, save_json, sha256_file, write_rows)

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_ig_diagnosis.yaml'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def state(old, new):
    if new > old:
        return 'gained'
    if new < old:
        return 'lost'
    return 'both_hit' if old else 'both_missed'


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, key), count=len(items), unique_originals=len({r['id'] for r in items}),
                 old_hits=sum(r['old_hit'] for r in items), new_hits=sum(r['new_hit'] for r in items),
                 I_detected=sum(r['I_hit'] for r in items), G_detected=sum(r['G_hit'] for r in items),
                 I_median=float(np.median([r['I'] for r in items])),
                 G_median=float(np.median([r['G'] for r in items])),
                 I_percentile_median=float(np.median([r['I_percentile'] for r in items])),
                 G_percentile_median=float(np.median([r['G_percentile'] for r in items])),
                 raw_G_share=float(np.median([r['raw_G_share'] for r in items])),
                 tail_G_share=float(np.median([r['tail_G_share'] for r in items])),
                 I_shift=float(np.median([r['I_shift'] for r in items])),
                 G_shift=float(np.median([r['G_shift'] for r in items]))) for key, items in groups.items()]


def collect(model, fusion, source, config, out):
    options = config['ig_diagnosis']
    fusion_config = load_config(fusion / 'config.yaml')['ig_fusion']
    seed, alpha = options['seed'], fusion_config['target_fpr']
    identities = read_json(resolve_path(options['identities']))['test']
    audit = read_json(source / f'{model}_audit.json')
    classes = audit['inputs']['classes']
    metrics = read_rows(fusion / 'metrics.csv')
    lookup = {(r['condition'], int(r['fold']), r['method']): r for r in metrics
              if r['model'] == model and int(r['seed']) == seed}
    records, normal_rows, scaling, controls = [], [], [], []
    with np.load(fusion / f'{model}_scores.npz', allow_pickle=False) as data, np.load(
            source / f'{model}_scores.npz', allow_pickle=False) as original:
        np.testing.assert_array_equal(data['labels'], [r['label'] for r in identities])
        truth = data['labels']
        predictions = {r: original[f'{r}_pred'] for r in ['normal', *fusion_config['conditions']]}
        for fold in range(3):
            prefix = f's{seed}_f{fold}_'
            test = data[f'{prefix}test_ids']
            fit = data[f'{prefix}fit_ids']
            mappings = {m: {k: data[f'{prefix}{m}_map_{k}'] for k in
                           ('ordered', 'x', 'y', 'high', 'at_high', 'slope')} for m in ('I', 'G')}
            normal_i, normal_g = [data[f'{prefix}{m}_normal'] for m in ('I', 'G')]
            for m, raw in [('I', normal_i), ('G', normal_g)]:
                np.testing.assert_array_equal(np.sort(raw[fit]), mappings[m]['ordered'])
            ai, ag = [float(mappings[m]['slope']) for m in ('I', 'G')]
            scaling.append(dict(model=model, fold=fold, slope_I=ai, slope_G=ag, G_relative_weight=ag/ai,
                fit_I_q80=float(np.quantile(normal_i[fit], .8)), fit_I_q95=float(mappings['I']['high']),
                fit_G_q80=float(np.quantile(normal_g[fit], .8)), fit_G_q95=float(mappings['G']['high']),
                normal_I_std=float(normal_i[fit].std()), normal_G_std=float(normal_g[fit].std())))
            for condition in ['normal', *fusion_config['conditions']]:
                iv, gv = [data[f'{prefix}{m}_{condition}'] for m in ('I', 'G')]
                fi, ti = map_values(iv, mappings['I'])
                fg, tg = map_values(gv, mappings['G'])
                if condition == 'normal':
                    normal_transformed = dict(linear_tail=ai*iv+ag*gv,
                        nonlinear_I_only=ti+ag*gv, nonlinear_G_only=ai*iv+tg)
                    continue
                success = data[f'{condition}_success'][test]
                old = data[f'{prefix}csrd_{condition}'][test]
                raw_threshold = float(lookup[(condition, fold, 'csrd')]['boundary'])
                transformed = dict(linear_tail=ai*iv+ag*gv,
                    nonlinear_I_only=ti+ag*gv, nonlinear_G_only=ai*iv+tg)
                for name, values in transformed.items():
                    boundary, fraction, _, _ = same_fpr_rule(normal_transformed[name][test], alpha)
                    hits = alarms(values[test], boundary, fraction)[success]
                    full_row = lookup[(condition, fold, 'tail_sum')]
                    full_hits = alarms(data[f'{prefix}tail_sum_{condition}'][test],
                                       float(full_row['boundary']), float(full_row['tie_fraction']))[success]
                    controls.append(dict(model=model, fold=fold, condition=condition, method=name,
                        n_success=int(success.sum()), n_hit=float(hits.sum()),
                        agreement_with_full=int((hits == full_hits).sum()),
                        control_only_hits=float(np.maximum(hits-full_hits, 0).sum()),
                        full_only_hits=float(np.maximum(full_hits-hits, 0).sum()),
                        auroc=area(normal_transformed[name][test], values[test][success])))
                for method in ('cdf_max', 'tail_max', 'tail_sum'):
                    mr, br = lookup[(condition, fold, method)], lookup[(condition, fold, 'csrd')]
                    threshold = float(mr['boundary'])
                    scores = data[f'{prefix}{method}_{condition}'][test]
                    old_hit = alarms(old, raw_threshold, float(br['tie_fraction']))
                    new_hit = alarms(scores, threshold, float(mr['tie_fraction']))
                    old_frozen = alarms(old, float(br['frozen_threshold']))
                    new_frozen = alarms(scores, float(mr['frozen_threshold']))
                    for hit, row in [(old_hit, br), (new_hit, mr)]:
                        np.testing.assert_allclose(hit[success].sum(), float(row['matched_hits']), atol=1e-10)
                    ihit = alarms(iv[test], float(lookup[(condition, fold, 'I')]['boundary']))
                    ghit = alarms(gv[test], float(lookup[(condition, fold, 'G')]['boundary']))
                    for j in np.flatnonzero(success):
                        idx = int(test[j])
                        identity = identities[idx]
                        records.append(dict(model=model, fold=fold, method=method, condition=condition,
                            id=idx, path=identity['path'], scene=identity['scene'], angle=identity['angle'],
                            true_class=classes[int(truth[idx])],
                            predicted_class=classes[int(predictions[condition][idx])],
                            group=state(old_hit[j], new_hit[j]), old_hit=old_hit[j], new_hit=new_hit[j],
                            frozen_group=state(old_frozen[j], new_frozen[j]), old_frozen_hit=old_frozen[j], new_frozen_hit=new_frozen[j],
                            I_hit=ihit[j], G_hit=ghit[j], I=float(iv[idx]), G=float(gv[idx]),
                            normal_I=float(normal_i[idx]), normal_G=float(normal_g[idx]),
                            I_shift=float(iv[idx]-normal_i[idx]), G_shift=float(gv[idx]-normal_g[idx]),
                            I_percentile=float(fi[idx]), G_percentile=float(fg[idx]), tail_I=float(ti[idx]), tail_G=float(tg[idx]),
                            raw_G_share=float(gv[idx]/(iv[idx]+gv[idx])), tail_G_share=float(tg[idx]/(ti[idx]+tg[idx])),
                            old_score=float(old[j]), old_threshold=raw_threshold, new_score=float(scores[j]), new_threshold=threshold,
                            old_margin=float(old[j]/raw_threshold-1), new_margin=float(scores[j]/threshold-1),
                            I_above_q95=int(iv[idx]>mappings['I']['high']), G_above_q95=int(gv[idx]>mappings['G']['high'])))
            for method in ('cdf_max', 'tail_max', 'tail_sum'):
                row = lookup[(fusion_config['conditions'][0], fold, method)]
                old_row = lookup[(fusion_config['conditions'][0], fold, 'csrd')]
                old_hit = alarms(data[f'{prefix}csrd_normal'][test], float(old_row['boundary']), float(old_row['tie_fraction']))
                new_hit = alarms(data[f'{prefix}{method}_normal'][test], float(row['boundary']), float(row['tie_fraction']))
                _, nti = map_values(normal_i, mappings['I'])
                _, ntg = map_values(normal_g, mappings['G'])
                for j, idx in enumerate(test):
                    normal_rows.append(dict(model=model, fold=fold, method=method, id=int(idx),
                        path=identities[idx]['path'], true_class=classes[int(truth[idx])],
                        prediction_correct=int(predictions['normal'][idx] == truth[idx]),
                        group=state(old_hit[j], new_hit[j]), old_hit=old_hit[j], new_hit=new_hit[j],
                        I=float(normal_i[idx]), G=float(normal_g[idx]), tail_I=float(nti[idx]), tail_G=float(ntg[idx])))
    return records, normal_rows, scaling, controls


def examples(records, options):
    chosen = []
    for model in options['models']:
        for group in ('gained', 'lost'):
            subset = [r for r in records if r['model'] == model and r['method'] == 'tail_sum'
                      and r['condition'] == options['examples_condition'] and r['group'] == group]
            change = np.array([abs(r['new_margin'] - r['old_margin']) for r in subset])
            for kind, index in [('median_change', int(np.argmin(abs(change - np.median(change))))),
                                ('largest_change', int(np.argmax(change)))]:
                chosen.append(dict(example_kind=kind, **subset[index]))
    return chosen


def figures(output, options, selected, source, fusion, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig, axes = plt.subplots(len(selected), 3, figsize=(10, 2.4*len(selected)), constrained_layout=True)
    hashes = {}
    identities = read_json(resolve_path(options['identities']))['test']
    arrays = {}
    for axis, row in zip(axes, selected):
        image_path = resolve_path(options['dataset_root']) / row['path']
        hashes[row['path']] = sha256_file(image_path)
        assert hashes[row['path']] == identities[row['id']]['png_sha256']
        audit = read_json(source / f"{row['model']}_audit.json")['inputs']
        key = (row['model'], row['condition'])
        if key not in arrays:
            path = resolve_path(audit['evaluation_cache']) / row['model'] / row['condition'] / 'adv_images.npy'
            manifest = read_json(path.parent / 'manifest.json')
            assert manifest['checkpoint_sha256'] == audit['checkpoint_sha256']
            arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)
        clean = np.asarray(Image.open(image_path).convert('L'), dtype=float) / 255
        changed = arrays[key][row['id'], 0]
        delta = changed-clean
        axis[0].imshow(clean, cmap='gray', vmin=0, vmax=1)
        axis[1].imshow(changed, cmap='gray', vmin=0, vmax=1)
        axis[2].imshow(delta, cmap='RdBu_r', vmin=-4/255, vmax=4/255)
        axis[0].set_title(f"{MODELS[row['model']]} / {row['group']} / ID {row['id']}\n{row['true_class']} -> {row['predicted_class']}")
        axis[1].set_title(f"S {row['old_score']:.3f} / threshold {row['old_threshold']:.3f}\nT {row['new_score']:.3f} / threshold {row['new_threshold']:.3f}")
        axis[2].set_title(f"perturbation x display scale\nI={row['I']:.3f}, G={row['G']:.3f}")
        for a in axis:
            a.axis('off')
    fig.savefig(output / 'sample_pairs.png', dpi=150)
    plt.close(fig)
    save_json(output / 'example_image_hashes.json', hashes)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for axis, model in zip(axes, options['models']):
        with np.load(fusion / f'{model}_scores.npz', allow_pickle=False) as data:
            prefix = f"s{options['seed']}_f0_"
            ids = data[f'{prefix}test_ids']
            ni, ng = [data[f'{prefix}{m}_normal'][ids] for m in ('I', 'G')]
            mappings = {m: {k: data[f'{prefix}{m}_map_{k}'] for k in ('ordered', 'x', 'y', 'high', 'at_high', 'slope')}
                        for m in ('I', 'G')}
            condition = options['examples_condition']
            subset = [r for r in records if r['model'] == model and r['fold'] == 0
                      and r['condition'] == condition and r['method'] == 'tail_sum']
            xmax = float(np.quantile([*ni, *[r['I'] for r in subset]], .99))*1.1
            ymax = float(np.quantile([*ng, *[r['G'] for r in subset]], .99))*1.1
            x, y = np.meshgrid(np.linspace(0, xmax, 350), np.linspace(0, ymax, 350))
            transformed = map_values(x, mappings['I'])[1]+map_values(y, mappings['G'])[1]
            axis.contour(x, y, x+y, levels=[subset[0]['old_threshold']], colors=['#222222'], linestyles=['--'])
            axis.contour(x, y, transformed, levels=[subset[0]['new_threshold']], colors=['#7b3294'])
            axis.scatter(ni, ng, c='#bbbbbb', s=7, alpha=.35)
            for group, color in [('both_hit', '#2878b5'), ('both_missed', '#dddddd'), ('gained', '#e68a22'), ('lost', '#d62728')]:
                part = [r for r in subset if r['group'] == group]
                axis.scatter([r['I'] for r in part], [r['G'] for r in part], c=color, s=13, alpha=.7)
            axis.set(xlim=(0,xmax), ylim=(0,ymax), xlabel='Independent fitting cost I', ylabel='Shared constraint cost G',
                     title=f'{MODELS[model]} / AutoAttack 4/255 / fold 0')
            axis.grid(alpha=.15)
    fig.legend(handles=[Line2D([0],[0],color='#222222',linestyle='--',label='Original CSRD boundary'),
                        Line2D([0],[0],color='#7b3294',label='Calibrated sum boundary'),
                        Line2D([0],[0],marker='o',color='w',markerfacecolor='#e68a22',label='Newly detected'),
                        Line2D([0],[0],marker='o',color='w',markerfacecolor='#d62728',label='Lost detection')],
               loc='outside upper center', ncol=4)
    fig.savefig(output / 'decision_boundaries.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    config = load_config(parser.parse_args().config)
    options = config['ig_diagnosis']
    fusion = resolve_path(options['fusion_run'])
    source = resolve_path(load_config(fusion / 'config.yaml')['ig_fusion']['source_run'])
    output = create_run(config, 'mstar-csrd-ig-diagnosis')
    print(f'RUN_DIR={output}', flush=True)
    all_records, normals, scaling, controls = [], [], [], []
    try:
        for model in options['models']:
            for dest, rows in zip((all_records, normals, scaling, controls), collect(model, fusion, source, config, output), strict=True):
                dest.extend(rows)
        groups = grouped(all_records, ('model', 'method', 'group'))
        conditions = grouped(all_records, ('model', 'method', 'condition', 'group'))
        categories = grouped(all_records, ('model', 'method', 'true_class', 'group'))
        selected = examples(all_records, options)
        for filename, rows in [('samples', all_records), ('groups', groups), ('by_condition_group', conditions),
                               ('by_class_group', categories), ('normal_samples', normals), ('scaling', scaling),
                               ('controls', controls), ('examples', selected)]:
            write_rows(output / f'{filename}.csv', rows)
        archived_pairs = read_rows(fusion / 'paired.csv')
        for model in options['models']:
            for method in ('cdf_max', 'tail_max', 'tail_sum'):
                subset = [r for r in all_records if r['model']==model and r['method']==method]
                pair = next(r for r in archived_pairs if r['model']==model and r['method']==method
                            and r['baseline']=='csrd' and r['protocol']=='matched')
                for key, sign in [('gained', 1), ('lost', -1)]:
                    amount = sum(max(sign*(r['new_hit']-r['old_hit']), 0) for r in subset)
                    np.testing.assert_allclose(amount, float(pair[key]), atol=1e-9)
        figures(output, options, selected, source, fusion, all_records)
        save_json(output / 'verification.json', dict(status='passed', sample_rows=len(all_records),
            checks=['archived per-fold hit counts', 'archived gained/lost expectations', 'normal-only map fitting',
                    'sample labels/order', 'example attack checkpoint binding']))
        files = [fusion / 'config.yaml', fusion / 'metrics.csv', fusion / 'paired.csv', resolve_path(options['identities'])]
        files += [r / f'{m}_scores.npz' for r in (fusion, source) for m in options['models']]
        save_json(output / 'source_manifest.json', {str(p.relative_to(resolve_path('.'))): sha256_file(p) for p in files})
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'diagnosis_complete', sample_rows=len(all_records))
    for row in groups:
        if row['method']=='tail_sum':
            print(row, flush=True)
    print('SCALING', scaling, flush=True)


if __name__ == '__main__':
    main()
