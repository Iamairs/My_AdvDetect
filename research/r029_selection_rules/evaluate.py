"""Evaluate selected CSRD layouts by acquisition group and held-out perturbation family."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from extract import finish_run, load_config, read_json, resolve_path, save_json
from advdetect.evaluation.metrics import calibrate_threshold


TARGET_FPR = .05
FAMILIES = ('pgd', 'autoattack')
CONTRASTS = (
    ('A_global', 'fixed'), ('A_global', 'A_single'), ('A_global', 'A_global_raw'),
    ('A_reselect_raw', 'fixed_raw'), ('A_global', 'A_anchored'),
    ('fixed', 'fixed_raw'), ('B_guarded', 'A_global'), ('B_unguarded', 'A_global'),
    ('B_guarded', 'A_reselect_raw'), ('B_unguarded', 'A_reselect_raw'),
    ('C_proxy_boundary', 'fixed'), ('C_proxy_boundary', 'C_proxy_uniform'),
    ('C_proxy_boundary', 'C_proxy_matched'),
    ('C_proxy_boundary', 'C_structure'), ('A_boundary', 'C_proxy_boundary'),
)


def folds(labels, scenes, options):
    def split(ids, count, seed):
        groups = StratifiedGroupKFold(count, shuffle=True, random_state=seed)
        for left, right in groups.split(ids, labels[ids], scenes[ids]):
            yield ids[left], ids[right]

    seed = options['split_seed']
    for index, (inner, test) in enumerate(split(np.arange(len(labels)), options['folds'], seed)):
        dev, cal = next(split(inner, 3, seed + 1 + index))
        halves = next(split(dev, 2, seed + 11 + index))
        parts = [*halves, cal, test]
        if sum(map(len, parts)) != len(labels) or any(
            np.intersect1d(scenes[a], scenes[b]).size for a, b in combinations(parts, 2)
        ):
            raise ValueError('Acquisition groups overlap')
        yield dev, cal, test, halves


def cutoff(normal):
    size = normal.shape[-1]
    rank = size - int(TARGET_FPR * size)
    return np.partition(normal, rank - 1, axis=-1)[..., rank - 1]


def normal_transform(scores, predictions, dev, class_count, shrink):
    clean = scores[:, dev]
    center, top = np.quantile(clean, [.5, .95], axis=1)
    spread = np.maximum(top - center, 1e-10)
    loc = np.repeat(center[:, None], class_count, axis=1)
    scl = np.repeat(spread[:, None], class_count, axis=1)
    for label in range(class_count):
        class_scores = clean[:, predictions[dev] == label]
        count = class_scores.shape[1]
        if count:
            weight = count / (count + shrink)
            midpoint, high = np.quantile(class_scores, [.5, .95], axis=1)
            loc[:, label] += weight * (midpoint - center)
            scl[:, label] += weight * (np.maximum(high - midpoint, 1e-10) - spread)
    return loc, scl


def choose(values, candidates, layouts, anchor):
    return int(max(candidates, key=lambda i: (round(float(values[i]), 12), i == anchor, -len(layouts[i]), -i)))


def utility(normal, positives):
    threshold = cutoff(normal)[:, None]
    return np.mean([(item > threshold).mean(axis=1) for item in positives], axis=0)


def normal_proxy(normal, wrong_reference, candidate_ids, layouts, fixed):
    values = utility(normal, [wrong_reference])
    return choose(values, candidate_ids, layouts, fixed), values


def conditional_routes(normal, conditions, prediction, success, dev, halves, layouts, candidate_ids, anchor,
                       options, class_count):
    guarded = [anchor] * class_count
    unguarded = guarded.copy()
    log = []
    for label in range(class_count):
        def measure(ids):
            clean = normal[:, ids[prediction['normal'][ids] == label]]
            positives = [scores[:, ids[(prediction[key][ids] == label) & success[key][ids]]]
                         for key, scores in conditions.items()]
            counts = [clean.shape[1], *[item.shape[1] for item in positives]]
            if counts[0] < options['conditional_min_normal_half'] or min(counts[1:]) < options['conditional_min_attack_half']:
                return counts, None
            return counts, utility(clean, positives)

        full_n, full = measure(dev)
        fit_n, fit = measure(halves[0])
        check_n, check = measure(halves[1])
        if full is not None:
            unguarded[label] = choose(full, candidate_ids, layouts, anchor)
        logrow = dict(label=label, full_n=full_n, fit_n=fit_n, check_n=check_n, proposed=anchor,
                      guarded=anchor, unguarded=unguarded[label], fit_gain=None, check_gain=None, reason='support')
        if fit is not None and check is not None:
            proposal = choose(fit, candidate_ids, layouts, anchor)
            gain, validation = float(fit[proposal] - fit[anchor]), float(check[proposal] - check[anchor])
            change = min(gain, validation) >= options['conditional_min_gain']
            guarded[label] = proposal if change else anchor
            logrow.update(proposed=proposal, guarded=guarded[label], fit_gain=gain, check_gain=validation,
                          reason='changed' if change else 'anchor' if proposal == anchor else 'not_confirmed')
        log.append(logrow)
    return guarded, unguarded, log


def finite_rho(a, b):
    return float(spearmanr(a, b).statistic) if np.unique(a).size > 1 and np.unique(b).size > 1 else None


def selected(scores, predictions, route):
    return scores[np.asarray(route)[predictions], np.arange(len(predictions))]


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def report_one(run, model, options):
    inputs = read_json(run / f'{model}_inputs.json')
    candidate_book = read_json(run / f'{model}_candidate_lock.json')
    condition_names = inputs['conditions']
    roles = ['normal', 'cal17', 'rival', *condition_names]
    class_count = len(inputs['classes'])
    metrics, class_metrics, ranks, locks, pairs = [], [], [], [], []
    saved = {}
    with np.load(run / f'{model}_scores.npz', allow_pickle=False) as bundle:
        labels, scenes = bundle['labels'], bundle['scenes']
        prediction = {name: bundle[f'{name}_pred'] for name in roles if name != 'rival'}
        prediction['rival'] = bundle['rival_class']
        success = {key: (prediction['normal'] == labels) & (prediction[key] != labels) for key in condition_names}
        partitions = list(folds(labels, scenes, options))
        np.testing.assert_array_equal(np.sort(np.concatenate([item[2] for item in partitions])), np.arange(len(labels)))
        saved.update(scenes=scenes, labels=labels, **{f'{c}_success': v for c, v in success.items()},
                     **{f'{c}_pred': values for c, values in prediction.items()})
        for budget, recipe in candidate_book['budgets'].items():
            layouts, control = recipe['layouts'], recipe['control']
            fixed = control['fixed']
            boundary, uniform, matched = [recipe['members'][key] for key in ('boundary', 'uniform', 'uniform_matched')]
            all_auto = sorted(set(boundary) | set(uniform))
            if not boundary or not uniform or not matched:
                raise ValueError(f'No feasible automatically derived layout for {model}/{budget}')
            raw = {key: bundle[f'{budget}_{key}'] for key in roles}
            for fold, (dev, cal, test, halves) in enumerate(partitions):
                centers, scales = normal_transform(
                    raw['normal'], prediction['normal'], dev, class_count, options['normal_scale_shrink'],
                )
                normalized = {key: (values - centers[:, prediction[key]]) / scales[:, prediction[key]]
                              for key, values in raw.items()}
                c_pick, proxy = normal_proxy(normalized['normal'][:, dev], normalized['rival'][:, dev],
                                             boundary, layouts, None)
                u_pick, _ = normal_proxy(normalized['normal'][:, dev], normalized['rival'][:, dev],
                                         uniform, layouts, None)
                m_pick, _ = normal_proxy(normalized['normal'][:, dev], normalized['rival'][:, dev],
                                         matched, layouts, None)
                for source in FAMILIES:
                    source_conditions = {key: normalized[key] for key in condition_names if key.startswith(source)}
                    target_conditions = [key for key in condition_names if not key.startswith(source)]
                    actual = utility(normalized['normal'][:, dev],
                                     [values[:, dev[success[key][dev]]] for key, values in source_conditions.items()])
                    best = choose(actual, all_auto, layouts, None)
                    anchored = choose(actual, sorted(set(all_auto) | {fixed}), layouts, fixed)
                    raw_utility = utility(raw['normal'][:, dev],
                                          [raw[key][:, dev[success[key][dev]]] for key in source_conditions])
                    raw_best = choose(raw_utility, all_auto, layouts, None)
                    best_boundary = choose(actual, boundary, layouts, None)
                    single = choose(actual, [i for i in all_auto if len(layouts[i]) == 1], layouts, None)
                    b_route, u_route, route_log = conditional_routes(
                        normalized['normal'], source_conditions, prediction, success, dev, halves, layouts,
                        candidate_ids=all_auto, anchor=best, options=options, class_count=class_count,
                    )
                    global_choices = dict(fixed=fixed, fixed_raw=fixed, late_only=control['late_only'],
                                          uniform_structure=control['uniform_fixed'], C_structure=control['boundary_fixed'],
                                          A_global=best, A_global_raw=best, A_single=single, A_boundary=best_boundary,
                                          A_anchored=anchored, A_reselect_raw=raw_best,
                                          C_proxy_boundary=c_pick, C_proxy_uniform=u_pick, C_proxy_matched=m_pick)
                    routes = {key: [choice] * class_count for key, choice in global_choices.items()}
                    routes.update(B_guarded=b_route, B_unguarded=u_route)
                    locks.append(dict(budget=budget, fold=fold, source=source, dev=dev.tolist(), cal=cal.tolist(),
                                      test=test.tolist(), fit_half=halves[0].tolist(), check_half=halves[1].tolist(),
                                      routes=routes, class_gates=route_log))
                    counted_utility = utility(
                        normalized['normal'][:, test],
                        [normalized[key][:, test[success[key][test]]] for key in target_conditions],
                    )
                    rival_cases = {key: prediction[key][test] == prediction['rival'][test] for key in target_conditions}
                    eligible_cases = {key: success[key][test] for key in target_conditions}
                    partition_scores = [
                        [normalized[key][:, test[eligible_cases[key] & match(rival_cases[key])]] for key in target_conditions]
                        for match in (np.asarray, np.logical_not)
                    ]
                    rival_rank = [
                        finite_rho(proxy[boundary], utility(normalized['normal'][:, test], subsets)[boundary])
                        if all(part.shape[1] for part in subsets) else None
                        for subsets in partition_scores
                    ]
                    ranks.append(dict(model=model, budget=budget, fold=fold, source=source,
                                      boundary_candidates=len(boundary), uniform_candidates=len(uniform),
                                      matched_candidates=len(matched),
                                      stage_count=len(candidate_book['segments']),
                                      proxy_rho_source=finite_rho(proxy[boundary], actual[boundary]),
                                      proxy_rho_target=finite_rho(proxy[boundary], counted_utility[boundary]),
                                      proxy_rho_target_rival=rival_rank[0], proxy_rho_target_other=rival_rank[1],
                                      n_rival=sum(int((eligible_cases[key] & rival_cases[key]).sum()) for key in target_conditions),
                                      n_positive=sum(int(values.sum()) for values in eligible_cases.values()),
                                      actual_rho_target=finite_rho(actual[boundary], counted_utility[boundary]),
                                      proxy_pick=c_pick, supervised_pick=best_boundary,
                                      proxy_selected_target_tpr=counted_utility[c_pick],
                                      supervised_selected_target_tpr=counted_utility[best_boundary]))
                    for method, route in routes.items():
                        data = raw if method.endswith('_raw') else normalized
                        clean = selected(data['normal'], prediction['normal'], route)
                        historical_cal = selected(data['cal17'], prediction['cal17'], route)
                        threshold = float(cutoff(clean[test]))
                        cal15 = calibrate_threshold(clean[cal], TARGET_FPR)['threshold']
                        cal17 = calibrate_threshold(historical_cal, TARGET_FPR)['threshold']
                        for key in target_conditions:
                            adv = selected(data[key], prediction[key], route)
                            row, class_rows = evaluate_row(model, budget, fold, source, key, method, test, clean, adv,
                                                           labels, prediction, success[key], threshold, cal15, cal17)
                            metrics.append(row)
                            class_metrics.extend(class_rows)
                            prefix = f'{budget}_{key}_{method}'
                            regions = {'clean': (len(labels), test, clean[test]),
                                       'adv': (len(labels), test, adv[test]),
                                       'cal': ((len(partitions), len(labels)), (fold, cal), clean[cal]),
                                       'cal17': ((len(partitions), len(historical_cal)), fold, historical_cal)}
                            for name, (shape, index, values) in regions.items():
                                dest = saved.setdefault(prefix + '_' + name, np.full(shape, np.nan))
                                dest[index] = values
                            for suffix, cut in (('matched', threshold), ('frozen', cal15)):
                                key_hits = prefix + '_' + suffix
                                hit = saved.setdefault(key_hits, np.zeros(len(labels), dtype=bool))
                                hit[test] = (adv[test] > cut) & success[key][test]
            pairs.extend(paired_rows(model, budget, condition_names, scenes, success, saved, options))
    save_json(run / f'{model}_selection_locks.json', locks)
    np.savez_compressed(run / f'{model}_evaluation.npz', **saved)
    return metrics, class_metrics, ranks, pairs


def evaluate_row(model, budget, fold, source, key, method, test, clean, adv, labels, prediction, success,
                 threshold, cal15, cal17):
    clean_test, adv_test = clean[test], adv[test]
    eligible = success[test]
    y = np.r_[np.zeros(len(test), dtype=int), np.ones(eligible.sum(), dtype=int)]
    y_all = np.r_[np.zeros(len(test), dtype=int), np.ones(len(test), dtype=int)]
    hit = adv_test > threshold
    frozen = adv_test > cal15
    common = dict(model=model, budget=budget, fold=fold, source=source, condition=key, method=method)
    row = dict(**common, n_clean=len(test), n_positive=int(eligible.sum()),
               auroc=roc_auc_score(y, np.r_[clean_test, adv_test[eligible]]),
               auroc_all=roc_auc_score(y_all, np.r_[clean_test, adv_test]),
               n_hit=int((eligible & hit).sum()), n_frozen_hit=int((eligible & frozen).sum()),
               n_fp=int((clean_test > threshold).sum()), n_frozen_fp=int((clean_test > cal15).sum()),
               n_old_fp=int((clean_test > cal17).sum()), matched_threshold=threshold,
               cal15_threshold=cal15, cal17_threshold=cal17)
    class_rows = []
    for label in np.unique(labels):
        clean_to = prediction['normal'][test] == label
        positives_to = eligible & (prediction[key][test] == label)
        class_rows.append(dict(**common, label=label, n_clean=int(clean_to.sum()), n_positive=int(positives_to.sum()),
                               n_hit=int((positives_to & hit).sum()), n_frozen_hit=int((positives_to & frozen).sum()),
                               n_fp=int((clean_to & (clean_test > threshold)).sum()),
                               n_frozen_fp=int((clean_to & (clean_test > cal15)).sum())))
    return row, class_rows


def paired_rows(model, budget, conditions, scenes, success, saved, options):
    group_ids, groups = np.unique(scenes, return_inverse=True)
    count = len(group_ids)
    eligible = np.stack([success[c] for c in conditions])
    matrix = np.stack([np.bincount(groups, weights=x, minlength=count) for x in eligible])
    rng = np.random.default_rng(options['split_seed'])
    draws = rng.integers(count, size=(options['bootstrap_repeats'], count))
    denominator = matrix[:, draws].sum(axis=2)
    for method, comparator in CONTRASTS:
        for threshold_type in ('matched', 'frozen'):
            hit, reference = [np.stack([saved[f'{budget}_{key}_{name}_{threshold_type}'] for key in conditions])
                              for name in (method, comparator)]
            diff = hit.astype(int) - reference
            votes = np.stack([np.bincount(groups, weights=x, minlength=count) for x in diff])
            sampled = (votes[:, draws].sum(axis=2) / denominator).mean(axis=0)
            low, high = np.quantile(sampled, [.025, .975])
            yield dict(model=model, budget=budget, method=method, comparator=comparator, threshold=threshold_type,
                       delta=np.mean(diff.sum(axis=1) / eligible.sum(axis=1)), low=low, high=high,
                       rescued=int((hit & ~reference).sum()), lost=int((reference & ~hit).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    if read_json(run / 'metadata.json')['status'] not in ('scores_complete', 'evaluation_complete'):
        raise ValueError('Expected completed scores')
    config = load_config(run / 'config.yaml')
    gathered = {key: [] for key in ('metrics', 'class_metrics', 'proxy_ranks', 'paired')}
    for model in config['run_models']:
        print(f'Evaluating {model}', flush=True)
        for key, rows in zip(gathered, report_one(run, model, config['selection_rules']), strict=True):
            gathered[key].extend(rows)
    for name, rows in gathered.items():
        write_rows(run / f'{name}.csv', rows)
    finish_run(run, 'evaluation_complete')


if __name__ == '__main__':
    main()
