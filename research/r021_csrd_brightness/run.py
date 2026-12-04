"""Diagnose radiometric sensitivity of the fixed CSRD configuration."""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/r018_aspect_reference'), str(ROOT/'research/r020_csrd_configuration')]
from fast_qp import CertifiedSimplexQP
from layer_evidence import CASES, MODELS, bootstrap, cached_batches, check_data, clean_batches, extract, read, table


def previous_module(alias, relative):
    spec = importlib.util.spec_from_file_location(alias,ROOT/relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


_directional = previous_module('previous_directional','research/r019_directional_reference/run.py')
_configuration = previous_module('previous_configuration','research/r020_csrd_configuration/run.py')
cost_at, weights_and_cost = _directional.cost_at,_directional.weights_and_cost
transformed_batches = _configuration.transformed_batches


def benign_batches(data, batch, case, gain, pixels):
    digests = []
    source = transformed_batches(data,dict(batch_size=batch),'translation',int(gain)) if case=='shift' else None
    for x in clean_batches(data,batch):
        mean = x.mean(dim=(-2,-1),keepdim=True)
        if case=='gain':
            y = gain*x
        elif case=='mean':
            y = x+(gain-1)*mean
        elif case=='contrast':
            y = mean+gain*(x-mean)
        elif case=='shift':
            y = next(source)
        else:
            raise ValueError(case)
        clipped = y.clamp(0,1)
        d = (clipped-x).flatten(1)
        digests.append(torch.stack((d.mean(1),d.square().mean(1).sqrt(),(clipped!=y).flatten(1).float().mean(1)),1).numpy())
        yield clipped
    pixels.extend(digests)


def solve(bank, query, labels, cfg):
    b = np.ascontiguousarray(bank.reshape(len(bank),bank.shape[1],-1))
    q = np.ascontiguousarray(query.reshape(len(query),-1))
    return weights_and_cost(b,q,labels,cfg,CertifiedSimplexQP)


def decomposition(bank, clean, altered, clean_label, altered_label, cfg):
    old_w, clean_joint, before_gap = solve(bank,clean,clean_label,cfg)
    _, same_joint, after_gap = solve(bank,altered,clean_label,cfg)
    _, switched_joint, switch_gap = solve(bank,altered,altered_label,cfg)
    full_bank = bank.reshape(len(bank),bank.shape[1],-1)
    locked = cost_at(full_bank,altered.reshape(len(altered),-1),clean_label,old_w,cfg['eta'])
    clean_independent, dark_independent, gaps = [],[],[before_gap,after_gap,switch_gap]
    for i in range(clean.shape[1]):
        _, a, ag = solve(bank[:,:,i:i+1],clean[:,i:i+1],clean_label,cfg)
        _, b, bg = solve(bank[:,:,i:i+1],altered[:,i:i+1],clean_label,cfg)
        clean_independent.append(a)
        dark_independent.append(b)
        gaps.extend((ag,bg))
    a, b = np.stack(clean_independent,axis=1),np.stack(dark_independent,axis=1)
    ac, bc = clean_joint-a.mean(1),same_joint-b.mean(1)
    if min(ac.min(),bc.min(),(locked-same_joint).min()) < -2*cfg['gap_limit']:
        raise ValueError('Unexpected decomposition sign')
    return dict(clean_joint=clean_joint, same_joint=same_joint, switched_joint=switched_joint,
                clean_independent=a,dark_independent=b,clean_shared_gap=ac,dark_shared_gap=bc,
                locked=locked,max_gap=np.array(max(gaps)))


def projections(train_neg, train_pos, cfg):
    learned, spectra = [],[]
    for i in range(train_neg.shape[1]):
        movement = (train_pos[:,i]-train_neg[:,i]).astype(np.float64)
        _, singular, vt = np.linalg.svd(movement,full_matrices=False)
        learned.append(vt.T)
        spectra.append((singular**2/np.square(singular).sum()).tolist())
    learned = np.stack(learned)
    width = learned.shape[1]
    strategies = {'original': None}
    for r in cfg['projection_ranks']:
        strategies[f'brightness_drop{r}'] = learned[:,:,:r]
    width_random = max(cfg['projection_ranks'])
    for seed in cfg['random_projection_seeds']:
        rng = np.random.default_rng(seed)
        strategies[f'random_drop{width_random}_{seed}'] = np.stack([
            np.linalg.qr(rng.standard_normal((width,width_random)),mode='reduced')[0]
            for _ in range(len(learned))])
    return strategies,spectra


def without_directions(x, basis):
    return x-np.einsum('...sr,sdr->...sd',np.einsum('...sd,sdr->...sr',x,basis),basis)


def ratios(x,basis):
    original = np.square(x).sum((1,2))
    removed = np.square(np.einsum('nsd,sdr->nsr',x,basis)).sum((1,2))
    return removed/np.maximum(original,1e-16)


def auc(clean,adv):
    return float(roc_auc_score(np.r_[np.zeros(len(clean)),np.ones(len(adv))],np.r_[clean,adv]))


def stable_threshold(normal, rate):
    return np.sort(normal)[int(np.ceil((len(normal)+1)*(1-rate)))-1]


def characterize(model, data, predictions, pixels, bank, cal, ev, truth, scenes, original, cfg):
    labels = predictions['clean']
    score = original.copy()
    limit = stable_threshold(score[cal],cfg['target_fpr'])
    clean_alarm = score[ev]>limit
    normal_rows, decom_rows, extra = [], [], {}
    for case, q in data.items():
        if case in ('clean',*CASES):
            continue
        p = predictions[case]
        real = solve(bank,q[ev],p[ev],cfg)[1]
        forced = solve(bank,q[ev],labels[ev],cfg)[1]
        extra[f'{case}__natural'] = real
        extra[f'{case}__fixed_class'] = forced
        same = labels[ev]==p[ev]
        alarm = real>limit
        color = pixels[case][ev]
        normal_rows.append(dict(model=model,condition=case,n=len(ev),normal_alarm=int(alarm.sum()),
                           fixed_class_alarm=int((forced>limit).sum()),new_alarm=int((alarm&~clean_alarm).sum()),
                           changed_label=int((~same).sum()),alarm_same_label=int((alarm&same).sum()),
                           n_same_label=int(same.sum()),accuracy=float((p[ev]==truth[ev]).mean()),
                           clean_accuracy=float((labels[ev]==truth[ev]).mean()),pixel_mean_delta=float(
                               np.mean(color[:,0])),rms_pixel_change=float(color[:,1].mean()),
                           clipping_fraction=float(color[:,2].mean()),
                           score_median=float(np.median(real)),threshold=float(limit)))
    for case in ('gain_0.88','mean_0.88','contrast_0.88','shift_-4'):
        details = decomposition(bank,data['clean'][ev],data[case][ev],labels[ev],predictions[case][ev],cfg)
        if not np.allclose(details['clean_joint'],original[ev],atol=1e-7,rtol=0):
            raise ValueError('Baseline score replay differs in decomposition')
        if not np.allclose(details['switched_joint'],extra[f'{case}__natural'],atol=1e-7,rtol=0):
            raise ValueError('Changed image score replay differs in decomposition')
        extra.update({f'{case}__{k}':v for k,v in details.items()})
        increase = details['same_joint']-details['clean_joint']
        independent = details['dark_independent']-details['clean_independent']
        shared = details['dark_shared_gap']-details['clean_shared_gap']
        if not np.allclose(increase,independent.mean(1)+shared,atol=1e-10,rtol=0):
            raise ValueError('CSRD decomposition does not add up')
        stable = labels[ev]==predictions[case][ev]
        new = ((details['same_joint']>limit)&~clean_alarm)
        for cohort, mask in (('all',np.ones(len(ev),dtype=bool)),('unchanged_label',stable),
                             ('new_alarm_unchanged_label',new&stable)):
            if not mask.any():
                continue
            difference = increase[mask]
            gap = shared[mask]
            lo, hi = bootstrap(difference,scenes[ev[mask]],cfg['bootstrap_repeats'],cfg['seed'])
            decom_rows.append(dict(model=model,condition=case,cohort=cohort,n=int(mask.sum()),
                                   joint_mean_increase=float(difference.mean()),joint_ci_low=lo,joint_ci_high=hi,
                                   independent_mean_increase=float(independent[mask].mean()),
                                   shared_extra_mean_increase=float(gap.mean()),
                                   refit_relief=float((details['locked']-details['same_joint'])[mask].mean()),
                                   fixed_weight_mean_increase=float((details['locked']-details['clean_joint'])[mask].mean()),
                                   l2_contribution=float(independent[mask,0].mean()/3),
                                   l3_contribution=float(independent[mask,1].mean()/3),
                                   l4_contribution=float(independent[mask,2].mean()/3)))
    return normal_rows,decom_rows,extra


def test_projection(model, data, predictions, cal,ev,truth,bank,strategies,whitening,cfg):
    active = ('clean','gain_0.88','gain_0.94','gain_1.12','mean_0.88','contrast_0.88','shift_-4',*CASES)
    rows,normals,energy,details = [], [], [], {}
    normal_names = set(active)-set(CASES)-{'clean'}
    target_rate = cfg['target_fpr']
    basis3 = strategies['brightness_drop3']
    rng3 = strategies['random_drop3_17']
    for case in active[1:]:
        vectors = data[case][ev]-data['clean'][ev]
        subset = (predictions['clean'][ev]==truth[ev])&(predictions[case][ev]!=truth[ev]) if case in CASES else np.ones(len(ev),bool)
        if subset.any():
            for name,basis in (('learned',basis3),('random',rng3)):
                values = ratios(vectors[subset],basis)
                energy.append(dict(model=model,condition=case,direction=name,n=len(values),
                                   median_fraction=float(np.median(values)),mean_fraction=float(values.mean())))
    for role,basis in {**strategies,'pca_no_axis_whitening':None}.items():
        def process(x):
            if role=='pca_no_axis_whitening':
                return x*whitening
            return x if basis is None else without_directions(x,basis)
        proto = process(bank)
        ids = np.r_[cal,ev]
        scores = {case:solve(proto,process(data[case][ids]),predictions[case][ids],cfg)[1] for case in active}
        normal = scores['clean'][len(cal):]
        limit = stable_threshold(scores['clean'][:len(cal)],target_rate)
        cutoff = np.sort(normal)[-1-int(target_rate*len(normal))]
        for case in ('clean',*sorted(normal_names)):
            values = scores[case][len(cal):]
            normals.append(dict(model=model,role=role,condition=case,n=len(values),threshold=limit,
                                frozen_alarm=int((values>limit).sum()),matched_alarm=int((values>cutoff).sum())))
        for case in CASES:
            mask = (predictions['clean'][ev]==truth[ev]) & (predictions[case][ev]!=truth[ev])
            score = scores[case][len(cal):][mask]
            rows.append(dict(model=model,role=role,condition=case,n=len(score),auroc=auc(normal,score),
                             auroc_all=auc(normal,scores[case][len(cal):]),frozen_hits=int((score>limit).sum()),
                             matched_hits=int((score>cutoff).sum())))
        details.update({f'{role}__{case}':v for case,v in scores.items()})
    return rows,normals,energy,details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_csrd_brightness.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT/args.config).read_text(encoding='utf-8'))
    cfg = {**yaml.safe_load((ROOT/cfg['base_config']).read_text(encoding='utf-8')),**cfg}
    source, baseline = ROOT/cfg['source_snapshot'],ROOT/cfg['configuration_run']
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()!=cfg['source_commit']:
        raise ValueError('Pinned project source invalid')
    sys.path[:0] = [str(source),str(source/'src')]
    from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
    from research.r002_shared_reference.detector import fit_transform,transform
    from research.r015_sar_benchmark.comparison import FeatureView

    out = create_run({**cfg,'output_root':str(ROOT/cfg['output_root'])},'mstar-csrd-brightness')
    print(f'RUN_DIR={out}',flush=True)
    try:
        split, audit = [read(baseline/f'{k}.json') for k in ('split','verification')]
        cal,ev = [np.asarray(split[k]) for k in ('calibration','evaluation')]
        save_json(out/'split.json',split)
        base,cache,weights = (ROOT/cfg[k] for k in ('dataset','cache','weights'))
        manifest = base/'conversion_manifest.json'
        bound = read(cache/'inputs.json')
        baseline_cfg = yaml.safe_load((baseline/'config.yaml').read_text(encoding='utf-8'))
        prior = read(ROOT/baseline_cfg['prior_run']/'verification.json')
        if not sha256_file(manifest)==bound['conversion_manifest_sha256']==prior['data_sha256']:
            raise ValueError('Conversion mismatch')
        sets = {s:MstarImages(base/s) for s in ('train','test')}
        records = check_data(sets,base,read(manifest),bound,sha256_file)
        scene = np.array([r['parent_scene'] for r in records['test']])
        if set(scene[cal])&set(scene[ev]) or set(scene)&{x['parent_scene'] for x in records['train']}:
            raise ValueError('Train, calibration and evaluation scenes overlap')
        truth = np.asarray(sets['test'].targets)
        feature_cfg = yaml.safe_load((source/'configs/experiments/studies/sar_benchmark/'
                                      'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
        torch.set_num_threads(4)
        device = torch.device(cfg['device'])
        totals = {k:[] for k in ('dose','decomposition','intervention_attack','intervention_normal','direction_energy')}
        confirmations = {}
        for model in MODELS:
            check = audit[model]
            checkpoint = weights/Path(read(cache/model/CASES[0]/'manifest.json')['checkpoint']).name
            if sha256_file(checkpoint)!=check['checkpoint_sha256']:
                raise ValueError(f'Frozen classifier mismatch: {model}')
            payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
            validate_classifier_dataset(payload,base)
            view = FeatureView(MstarClassifier(payload).to(device).eval(),feature_cfg[model])
            stages = [i-1 for i in cfg['stages']]
            _, train = extract(view,clean_batches(sets['train'],cfg['batch_size']),device)
            with threadpool_limits(limits=2):
                transformations = [fit_transform(train[i],cfg['wide_pca_dim']) for i in stages]
            dims = cfg['pca_dim']
            whitening = np.stack([x['std'][:dims].numpy() for x in transformations]).astype(float)
            whitening /= np.sqrt(np.square(whitening).mean(axis=1,keepdims=True))

            def embed(values):
                return np.stack([transform(values[i],t).numpy()[:,:dims] for i,t in
                                 zip(stages,transformations,strict=True)],axis=1)

            bank_map = read(baseline/f'{model}_reference_ids.json')
            refs = np.asarray(bank_map[str((tuple(stages),(32,32,32),cfg['reference_count'],'medoid',0))])
            bank = embed(train)[refs]
            preds, data, pixels = {}, {}, {}

            def capture(name,batches):
                pred,q = extract(view,batches,device)
                preds[name],data[name] = pred,embed(q)

            capture('clean',clean_batches(sets['test'],cfg['batch_size']))
            train_changed = []
            for factor in cfg['projection_factors']:
                _,q = extract(view,benign_batches(sets['train'],cfg['batch_size'],'gain',factor,[]),device)
                train_changed.append(embed(q))
            for kind, gains in [('gain',cfg['gain_factors']),('mean',[cfg['control_gain']]),
                                ('contrast',[cfg['control_gain']]),('shift',[-4])]:
                for gain in gains:
                    name = f'{kind}_{gain:g}'
                    change = []
                    capture(name,benign_batches(sets['test'],cfg['batch_size'],kind,gain,change))
                    pixels[name] = np.concatenate(change)
            for case in CASES:
                path = cache/model/case/'adv_images.npy'
                if sha256_file(path)!=prior['models'][model]['cached_cases'][case]['images_sha256']:
                    raise ValueError(f'Cache bytes differ: {model}/{case}')
                capture(case,cached_batches(np.load(path,mmap_mode='r',allow_pickle=False),cfg['batch_size']))
            del view
            print(f'{model}: frozen activations captured',flush=True)
            with np.load(baseline/f'{model}.npz',allow_pickle=False) as old,threadpool_limits(limits=2):
                if not np.array_equal(np.stack([preds[k] for k in ('clean',*CASES)]),old['predictions']):
                    raise ValueError('Classifier prediction replay differs')
                only_raw = solve(bank,data['clean'],preds['clean'],cfg)[1]
                ids = np.r_[cal,ev]
                max_err = float(np.max(np.abs(only_raw[ids]-old['original__score'][0])))
                if max_err>2e-6:
                    raise ValueError(f'Archived original score mismatch: {max_err}')
                dose,decom,details = characterize(model,data,preds,pixels,bank,cal,ev,truth,scene,only_raw,cfg)
                primary = next(r for r in dose if r['condition']=='gain_0.88')
                main_dec = next(r for r in decom if r['condition']=='gain_0.88' and r['cohort']=='new_alarm_unchanged_label')
                print(f"{model}: 0.88x gain {primary['normal_alarm']} alarms, "
                      f"{primary['fixed_class_alarm']} with class fixed, "
                      f"{main_dec['independent_mean_increase']/main_dec['joint_mean_increase']:.1%} "
                      "of newly flagged unchanged-label score increase from independent fit",flush=True)
                strategies,spectra = projections(*train_changed,cfg)
                attacked,normals,energy,projected = test_projection(
                    model,data,preds,cal,ev,truth,bank,strategies,whitening,cfg)
                altered_err = float(np.max(np.abs(projected['original__gain_0.88'][len(cal):]-old['original__brightness_0.88'])))
                # The historical controls were batched on the evaluation subset;
                # the new controls are batched on the whole test set.
                cut = float(primary['threshold'])
                dark_mismatch = int(np.count_nonzero(
                    (projected['original__gain_0.88'][len(cal):]>cut)!=(old['original__brightness_0.88']>cut)))
                if altered_err>2e-4 or dark_mismatch>1:
                    raise ValueError(f'Archived control differs: score {altered_err}, decisions {dark_mismatch}')
            payload = {'labels':truth,'scenes':scene,'reference_ids':refs,'original_all':only_raw,
                       **{f'pred__{k}':v for k,v in preds.items()},
                       **{f'pixels__{k}':v for k,v in pixels.items()},**details,**projected}
            np.savez_compressed(out/f'{model}.npz',**payload)
            for key,values in zip(totals,(dose,decom,attacked,normals,energy),strict=True):
                totals[key].extend(values)
                table(out/f'{key}.csv',totals[key])
            confirmations[model] = dict(checkpoint_sha256=check['checkpoint_sha256'],archived_score_max_error=max_err,
                                        archived_dark_score_max_error=altered_err,
                                        archived_dark_decision_mismatches=dark_mismatch,train_axis_energy=spectra)
            save_json(out/'verification.json',confirmations)
            print(f'{model}: cause and intervention tables saved',flush=True)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')


if __name__=='__main__':
    main()
