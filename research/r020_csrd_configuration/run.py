"""Explore standard CSRD configuration on frozen MSTAR images and caches."""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from fast_qp import CertifiedSimplexQP

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/r018_aspect_reference'))
from layer_evidence import CASES, MODELS, bootstrap, cached_batches, check_data, clean_batches, extract, qp_score, read, table


@dataclass(frozen=True)
class Spec:
    layers: tuple
    dims: tuple
    weights: tuple
    refs: int
    bank: str = 'medoid'
    seed: int = 0


def layer_spec(layers, width, refs):
    each, leftover = divmod(width, len(layers))
    return Spec(layers, tuple(each+(i < leftover) for i in range(len(layers))),
                (1.,)*len(layers), refs)


def key(spec):
    layer_names = ''.join(str(i+1) if i < 4 else 'H' for i in spec.layers)
    return f"{layer_names}:{sum(spec.dims)}:{','.join(f'{x:g}' for x in spec.weights)}:{spec.refs}:{spec.bank}:{spec.seed}"


class Study:
    def __init__(self, train, train_labels, query, pred, cfg, choose_medoids, solver):
        self.train, self.train_labels, self.query = train, train_labels, query
        self.pred, self.cfg, self.choose_medoids, self.solver = pred, cfg, choose_medoids, solver
        self.banks, self.bank_ids, self.max_gap, self.seconds = {}, {}, {}, {}
        self.classes = np.unique(train_labels)
        self.minimum_class_size = min(np.count_nonzero(train_labels == c) for c in self.classes)

    def fit_bank(self, spec):
        common = spec.layers if len(spec.layers) == 1 else (1, 2, 3)
        bank_key = (common, spec.dims if len(common) == 1 else (32, 32, 32),
                    spec.refs, spec.bank, spec.seed)
        if bank_key not in self.banks:
            packed = np.concatenate([self.train[layer][:, :dim] for layer, dim in
                                     zip(bank_key[0], bank_key[1], strict=True)], axis=1)
            ids = []
            for label in self.classes:
                hits = np.flatnonzero(self.train_labels == label)
                if spec.refs >= len(hits):
                    chosen = np.arange(len(hits))
                elif spec.bank == 'random':
                    chosen = np.random.default_rng(spec.seed+int(label)).choice(len(hits), spec.refs, replace=False)
                else:
                    chosen = self.choose_medoids(torch.from_numpy(packed[hits]), spec.refs,
                                                 self.cfg['seed']+int(label)).numpy()
                ids.append(hits[chosen])
            ids = np.stack(ids)
            self.banks[bank_key] = ids
            self.bank_ids[str(bank_key)] = ids.tolist()
        return self.banks[bank_key]

    def score(self, spec, views, pred):
        start = perf_counter()
        ids = self.fit_bank(spec)
        alpha = np.asarray(spec.weights)/sum(spec.weights)
        width = sum(spec.dims)
        factors = np.sqrt(alpha*width/np.asarray(spec.dims))
        values = np.concatenate([views[i][:, :n]*w for i,n,w in
                                 zip(spec.layers, spec.dims, factors, strict=True)], axis=1)
        bank = np.concatenate([self.train[i][ids, :n]*w for i,n,w in
                               zip(spec.layers, spec.dims, factors, strict=True)], axis=2)
        scores, gap = qp_score(bank, values, pred, self.cfg, self.solver)
        tag = key(spec)
        self.max_gap[tag] = max(gap, self.max_gap.get(tag, 0.))
        self.seconds[tag] = self.seconds.get(tag, 0.) + perf_counter()-start
        return scores

    def selection_scores(self, spec, ids):
        views = [np.concatenate([v[layer][ids] for v in self.query]) for layer in range(5)]
        return self.score(spec, views, self.pred[:, ids].reshape(-1)).reshape(len(self.pred), len(ids))


def auc(normal, altered):
    return float(roc_auc_score(np.r_[np.zeros(len(normal)), np.ones(len(altered))], np.r_[normal, altered]))


def roc_threshold(normal, fpr):
    return float(np.sort(normal)[-1-int(fpr*len(normal))])


def rank_configs(study, cfg, dev, success):
    rated, scoring = {}, []

    def assess(spec, axis):
        if spec not in rated:
            score = study.selection_scores(spec, dev)
            clean = score[0]
            limit = roc_threshold(clean, cfg['target_fpr'])
            attacked = [score[i, mask[dev]] for i, mask in enumerate(success, 1)]
            if any(not len(x) for x in attacked):
                raise ValueError('Missing attack-positive examples for development selection')
            rated[spec] = (float(np.mean([(x > limit).mean() for x in attacked])),
                           float(np.mean([auc(clean, x) for x in attacked])))
        tpr, value = rated[spec]
        scoring.append(dict(axis=axis, config=key(spec), layers=' '.join(str(x+1) for x in spec.layers),
                            dims=' '.join(map(str, spec.dims)), refs=spec.refs, dev_tpr=tpr, dev_auroc=value))
        return spec

    def best(specs):
        return min(specs, key=lambda s: (-rated[s][0], -rated[s][1], key(s)))

    refs = cfg['reference_count']
    winners = {}
    for width in cfg['widths']:
        singles = [(i,) for i in range(5) if study.train[i].shape[1] >= width]
        multis = [x for size in (2,3,4) for x in itertools.combinations(range(4), size)]
        singles = [assess(layer_spec(x, width, refs), 'layers_dimensions') for x in singles]
        multis = [assess(layer_spec(x, width, refs), 'layers_dimensions') for x in multis]
        winners[f'single{width}'] = best(singles)
        winners[f'shared{width}'] = best(multis)

    # Keep layers, dimensions and reference identity fixed for the weight sweep.
    template = winners['shared96']
    weights = {f'weight_{ratio:g}': assess(replace(template, weights=(float(ratio), *template.weights[1:])),
                                            'layer_weights') for ratio in cfg['weight_ratios']}
    weighted = best(weights.values())
    reference_sizes = {f'refs_{requested}': assess(replace(weighted, refs=min(requested, study.minimum_class_size)),
                                                  'reference_counts') for requested in cfg['reference_requests']}
    medoid64 = replace(weighted, refs=refs)
    random = {f'random_{seed}': assess(replace(medoid64, bank='random', seed=seed), 'reference_selection')
              for seed in cfg['random_seeds']}
    assess(medoid64, 'reference_selection')
    original = assess(layer_spec((1,2,3), 96, refs), 'original')
    tuned = best([weighted, *reference_sizes.values()])
    # Carry every one-factor contrast plus the preselected multi- and single-layer winners into evaluation.
    selected = dict(original=original, tuned=tuned, **winners, **weights, **reference_sizes, **random)
    return selected, scoring


def transformed_batches(data, cfg, source, strength):
    for images in clean_batches(data, cfg['batch_size']):
        if source == 'brightness':
            images = (images * strength).clamp(0, 1)
        elif source == 'contrast':
            mean = images.mean(dim=(-2,-1), keepdim=True)
            images = ((images-mean)*strength+mean).clamp(0, 1)
        elif source == 'translation':
            shift = abs(strength)
            padded = F.pad(images, (shift, shift, 0, 0), mode='replicate')
            start = shift-strength
            images = padded[..., start:start+images.shape[-1]]
        else:
            raise ValueError(source)
        yield images


def evaluate(model, configs, study, dev, cal, ev, success, scenes, labels, val_labels, normal_controls, cfg, calibrate):
    metrics, paired, normal_rows = [], [], []
    normal_preds = {case: data[0] for case, data in normal_controls.items()}
    frozen_scores, frozen_thresholds, matched_flags, abl_score = {}, {}, {}, {}
    all_ids = np.r_[cal, ev]
    fpr = cfg['target_fpr']
    for role, spec in configs.items():
        if spec not in abl_score:
            abl_score[spec] = study.selection_scores(spec, all_ids)
        score = abl_score[spec]
        clean = score[0, len(cal):]
        frozen = calibrate(score[0, :len(cal)], fpr)['threshold']
        matched = roc_threshold(clean, fpr)
        frozen_scores[role], frozen_thresholds[role] = score, frozen
        matched_flags[role] = []
        for i, (case, mask) in enumerate(zip(CASES, success, strict=True), 1):
            good = mask[ev]
            positive = score[i, len(cal):][good]
            matched_flags[role].append(positive > matched)
            metrics.append(dict(model=model, role=role, config=key(spec), condition=case, n_normal=len(ev),
                                n_success=int(good.sum()), auroc=auc(clean, positive),
                                auroc_all=auc(clean, score[i, len(cal):]), frozen_threshold=frozen,
                                frozen_fp=int((clean > frozen).sum()), frozen_hit=int((positive > frozen).sum()),
                                matched_fp=int((clean > matched).sum()), matched_hit=int((positive > matched).sum())))
    compared = [('tuned','original'), ('single96','original'), ('shared96','single96'),
                ('shared64','single64'), ('tuned','single96')]
    compared += [(role, 'weight_1') for role in configs if role.startswith('weight_') and role != 'weight_1']
    compared += [(role, 'refs_64') for role in configs if
                 (role.startswith('refs_') and role != 'refs_64') or role.startswith('random_')]
    for candidate, baseline in compared:
        for i, (case, mask) in enumerate(zip(CASES, success, strict=True)):
            a, b = matched_flags[candidate][i], matched_flags[baseline][i]
            delta = a.astype(float)-b
            lo, hi = bootstrap(delta, scenes[ev[mask[ev]]], cfg['bootstrap_repeats'], cfg['seed'])
            paired.append(dict(model=model, condition=case, candidate=candidate, baseline=baseline,
                               n=len(a), gained=int(np.count_nonzero(a & ~b)), lost=int(np.count_nonzero(b & ~a)),
                               tpr_delta=delta.mean(), ci_low=lo, ci_high=hi))
    control_roles = ('original','tuned','shared64','single64','single96')
    control_scores, control_cache = {}, {}
    for role in control_roles:
        spec, threshold = configs[role], frozen_thresholds[role]
        if spec not in control_cache:
            control_cache[spec] = {case: study.score(spec, values, pred)
                                   for case, (pred, values) in normal_controls.items()}
        control_scores[role] = control_cache[spec]
        clean_flags = frozen_scores[role][0, len(cal):] > threshold
        normal_rows.append(dict(model=model, role=role, normal_case='clean_15', n=len(ev),
                                false_positives=int(clean_flags.sum()), new_fp=0, removed_fp=0,
                                accuracy=float((study.pred[0, ev] == labels[ev]).mean())))
        for case, score in control_scores[role].items():
            flags = score > threshold
            truth = val_labels if case == 'clean_17' else labels[ev]
            paired_case = case.startswith(('brightness','contrast','translation'))
            normal_rows.append(dict(model=model, role=role, normal_case=case, n=len(flags),
                                    false_positives=int(flags.sum()),
                                    new_fp=int((flags & ~clean_flags).sum()) if paired_case else '',
                                    removed_fp=int((clean_flags & ~flags).sum()) if paired_case else '',
                                    accuracy=float((normal_preds[case] == truth).mean())))
    return metrics, paired, normal_rows, frozen_scores, normal_preds, control_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/aspect_reference/mstar_csrd_configuration.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    cfg = {**yaml.safe_load((ROOT / cfg['base_config']).read_text(encoding='utf-8')), **cfg}
    snapshot, prior = ROOT / cfg['source_snapshot'], ROOT / cfg['prior_run']
    if subprocess.check_output(['git','-C',str(snapshot),'rev-parse','HEAD'], text=True).strip() != cfg['source_commit']:
        raise ValueError('Pinned source differs')
    sys.path[:0] = [str(snapshot), str(snapshot/'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.evaluation.metrics import calibrate_threshold
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file
    from research.r002_shared_reference.detector import choose_medoids, fit_transform, transform
    from research.r015_sar_benchmark.comparison import FeatureView

    out = create_run({**cfg, 'output_root':str(ROOT/cfg['output_root'])}, 'mstar-csrd-configuration')
    print(f'RUN_DIR={out}', flush=True)
    try:
        base, cache, weights = (ROOT/cfg[k] for k in ('dataset','cache','weights'))
        audit = read(prior/'verification.json')
        binding = read(cache/'inputs.json')
        manifest = base/'conversion_manifest.json'
        if not sha256_file(manifest) == audit['data_sha256'] == binding['conversion_manifest_sha256']:
            raise ValueError('Conversion identity mismatch')
        ds = {s:MstarImages(base/s) for s in ('train','val','test')}
        records = check_data(ds, base, read(manifest), binding, sha256_file)
        labels, train_labels, val_labels = [np.asarray(ds[s].targets) for s in ('test','train','val')]
        scenes = np.array([r['parent_scene'] for r in records['test']])
        scene_train = {r['parent_scene'] for r in records['train']}
        if scene_train & {r['parent_scene'] for r in records['test']}:
            raise ValueError('Training scenes overlap the normal 15 degree evaluation')
        disjoint_17 = [i for i,r in enumerate(records['val']) if r['parent_scene'] not in scene_train]
        split = read(ROOT/cfg['split_run']/'split.json')
        dev, cal, ev = [np.array(split[k]) for k in ('development','calibration','evaluation')]
        groups = [set(scenes[ids]) for ids in (dev, cal, ev)]
        if len(set.union(*groups)) != sum(map(len,groups)):
            raise ValueError('Study split scene overlap')
        save_json(out/'split.json', split)
        save_json(out/'acquisition_overlap.json', dict(
            val_17_count=len(records['val']), disjoint_val_17_ids=disjoint_17,
            val_17_scenes_overlapping_training=len(scene_train & {r['parent_scene'] for r in records['val']})))
        feature_cfg = yaml.safe_load((snapshot/'configs/experiments/studies/sar_benchmark/'
                                     'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
        torch.set_num_threads(4)
        device = torch.device(cfg['device'])
        rankings, metrics, pairs, normal, checks = [], [], [], [], {}
        for name in MODELS:
            model_audit = audit['models'][name]
            checkpoint = weights/Path(read(cache/name/CASES[0]/'manifest.json')['checkpoint']).name
            digest = sha256_file(checkpoint)
            if not digest == binding['checkpoint_sha256'][name] == model_audit['checkpoint_sha256']:
                raise ValueError(f'Checkpoint mismatch: {name}')
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            validate_classifier_dataset(payload, base)
            view = FeatureView(MstarClassifier(payload).to(device).eval(), feature_cfg[name])
            _, train = extract(view, clean_batches(ds['train'], cfg['batch_size']), device)
            with threadpool_limits(limits=2):
                transforms = [fit_transform(x, cfg['wide_pca_dim']) for x in train]

            def embed(values):
                return [transform(x, params).numpy() for x,params in zip(values,transforms,strict=True)]

            q, predictions, controls = [], [], {}
            raw_cases = [clean_batches(ds['test'], cfg['batch_size'])]
            for case in CASES:
                raw_path = cache/name/case/'adv_images.npy'
                if sha256_file(raw_path) != model_audit['cached_cases'][case]['images_sha256']:
                    raise ValueError(f'Cache mismatch: {name}/{case}')
                images = np.load(raw_path, mmap_mode='r', allow_pickle=False)
                if images.shape != (len(labels),1,128,128) or images.dtype != np.float32:
                    raise ValueError(f'Unexpected cache format: {name}/{case}')
                raw_cases.append(cached_batches(images,cfg['batch_size']))
            with np.load(prior/f'{name}_evidence.npz', allow_pickle=False) as earlier:
                for case, batches in zip(('test',*CASES),raw_cases,strict=True):
                    pred, values = extract(view, batches, device)
                    if not np.array_equal(pred, earlier[f'{case}__prediction']):
                        raise ValueError(f'Frozen model replay differs: {name}/{case}')
                    predictions.append(pred)
                    q.append(embed(values))
            predictions = np.stack(predictions)
            success = (predictions[0] == labels) & (predictions[1:] != labels)
            val_pred, val_values = extract(view, clean_batches(ds['val'],cfg['batch_size']), device)
            controls['clean_17'] = (val_pred, embed(val_values))
            from torch.utils.data import Subset
            subset = Subset(ds['test'],ev.tolist())
            for source, strengths in (
                ('brightness',cfg['brightness_factors']), ('contrast',cfg['contrast_factors']),
                ('translation',cfg['translation_pixels']),
            ):
                for strength in strengths:
                    pred, features = extract(view, transformed_batches(subset,cfg,source,strength), device)
                    controls[f'{source}_{strength:g}'] = (pred,embed(features))
            del view
            print(f'{name}: frozen features captured, starting development grid', flush=True)
            with threadpool_limits(limits=2):
                study = Study(embed(train),train_labels,q,predictions,cfg,choose_medoids,CertifiedSimplexQP)
                chosen, ranks = rank_configs(study,cfg,dev,success)
                rankings.extend([dict(model=name,**r) for r in ranks])
                print(f'{name}: locked {key(chosen["tuned"])}; scoring held-out data', flush=True)
                result = evaluate(name,chosen,study,dev,cal,ev,success,scenes,labels,val_labels,controls,cfg,calibrate_threshold)
            m,p,n,score,normal_preds,normal_scores = result
            metrics.extend(m)
            pairs.extend(p)
            normal.extend(n)
            checks[name] = dict(checkpoint_sha256=digest, least_train_class=study.minimum_class_size,
                                locked={k:dict(key=key(v),**asdict(v)) for k,v in chosen.items()},
                                solver='active set with OSQP fallback', max_gap=max(study.max_gap.values()),
                                compute_seconds=study.seconds)
            payload = {f'{role}__score': arr for role,arr in score.items()}
            payload.update({f'{role}__{case}':arr for role,data in normal_scores.items() for case,arr in data.items()})
            payload.update({f'pred__{case}':arr for case,arr in normal_preds.items()})
            np.savez_compressed(out/f'{name}.npz', labels=labels, val_labels=val_labels, scenes=scenes,
                                predictions=predictions, **payload)
            save_json(out/f'{name}_reference_ids.json',study.bank_ids)
            for file, rows in (('development',rankings),('evaluation',metrics),('paired',pairs),('normal_controls',normal)):
                table(out/f'{file}.csv',rows)
            save_json(out/'verification.json',checks)
            print(f'{name}: held-out evaluation complete',flush=True)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')


if __name__=='__main__':
    main()
