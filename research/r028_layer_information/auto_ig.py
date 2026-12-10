"""Learn monotone IG weights from validation attacks before opening test scores."""
from __future__ import annotations

import argparse
from math import ceil

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold
from advdetect.evaluation.metrics import calibrate_threshold

from ig_fusion import (alarms, fit_mapping, map_values, metrics, resolve_path, save_json, sha256_file,
                       write_rows, load_config, finish_run)
from ig_fusion_diagnosis import read_json


def objective(weight, normal, positives, fraction, prior, regularization, margin):
    coefficient=np.array([weight,1-weight])
    negative=normal@coefficient
    k=max(1,ceil(fraction*len(normal)))
    hardest=np.sort(negative)[-k:]
    risk=np.mean([np.logaddexp(0, margin+hardest[:,None]-(positive@coefficient)[None,:]).mean()
                  for positive in positives])
    return float(risk+regularization*(weight-prior)**2)


def learn(normal, positives, fraction, prior, options):
    if not positives or any(not len(x) for x in positives):
        raise ValueError('No successful development attack in an allowed source budget')
    def loss(weight):
        return objective(weight,normal,positives,fraction,prior,options['regularization'],options['pairwise_margin'])
    result=minimize_scalar(loss,bounds=(0,1),method='bounded',options={'xatol':options['optimizer_tolerance']})
    if not result.success:raise ValueError(result.message)
    candidates=[0.,float(result.x),1.,float(prior)]
    chosen=min(candidates,key=loss)
    grid=np.array([loss(x) for x in np.linspace(0,1,101)])
    minimum_second=float(np.diff(grid,2).min())
    if minimum_second < -1e-8:raise ValueError('The declared objective failed numerical convexity check')
    if loss(chosen)>grid.min()+1e-7:raise ValueError('Continuous optimization worse than source-only check grid')
    return dict(weight_I=chosen,weight_G=1-chosen,loss=loss(chosen),prior_loss=loss(prior),
                minimum_grid_second_difference=minimum_second,optimizer_success=True,
                fraction=fraction,hard_normal_count=max(1,ceil(fraction*len(normal))))


def validation_splits(labels,scenes,options):
    for seed in options['split_seeds']:
        for fold,(fit,cal) in enumerate(StratifiedGroupKFold(options['folds'],shuffle=True,random_state=seed)
                                       .split(labels,labels,scenes)):
            if np.intersect1d(scenes[fit],scenes[cal]).size:raise ValueError('Weight and threshold scenes overlap')
            yield seed,fold,fit,cal


def fit_all(output,options):
    """This phase only opens validation archives created by prepare_auto_ig.py."""
    locks=[]
    source_manifest={}
    for model in options['models']:
        path=output/f'{model}_development.npz'
        source_manifest[path.name]=sha256_file(path)
        with np.load(path,allow_pickle=False) as data:
            clean=np.stack([data['I_normal'],data['G_normal']],axis=1)
            for seed,fold,fit,cal in validation_splits(data['labels'],data['scenes'],options):
                center,upper=np.quantile(clean[fit],options['normal_scale_quantiles'],axis=0)
                scale=np.maximum(upper-center,1e-8)
                prior=float(scale[0]/scale.sum())
                zn=(clean[fit]-center)/scale
                calz=(clean[cal]-center)/scale
                mappings={m:fit_mapping(development,options['tail_quantiles']) for m,development in
                          [('I',data['I_normal'][fit]),('G',data['G_normal'][fit])]}
                base_calibration=dict(csrd=data['csrd_normal'][cal],I=clean[cal,0],G=clean[cal,1],
                    tail_sum=map_values(clean[cal,0],mappings['I'])[1]+map_values(clean[cal,1],mappings['G'])[1])
                for protocol,conditions in options['source_protocols'].items():
                    positives=[]
                    counts={}
                    for c in conditions:
                        selected=fit[data[f'{c}_success'][fit]]
                        counts[c]=len(selected)
                        values=np.stack([data[f'I_{c}'][selected],data[f'G_{c}'][selected]],axis=1)
                        positives.append((values-center)/scale)
                    for method,fraction in [('auto_low_fpr',options['target_fpr']),('auto_full_auc',1.)]:
                        fitted=learn(zn,positives,fraction,prior,options)
                        coefficients=np.array([fitted['weight_I'],fitted['weight_G']])/scale
                        calibration={**base_calibration,method:calz@np.array([fitted['weight_I'],fitted['weight_G']])}
                        thresholds={m:calibrate_threshold(v,options['target_fpr']) for m,v in calibration.items()}
                        locks.append(dict(model=model,seed=seed,fold=fold,protocol=protocol,method=method,
                            normal_center=center.tolist(),normal_scale=scale.tolist(),prior_I=prior,
                            raw_coefficient_I=float(coefficients[0]),raw_coefficient_G=float(coefficients[1]),
                            raw_normalized_G=float(coefficients[1]/coefficients.sum()),
                            fit_ids=fit.tolist(),calibration_ids=cal.tolist(),fit_count=len(fit),
                            calibration_count=len(cal),source_success=counts,**fitted))
                        locks[-1]['frozen_thresholds']=thresholds
    save_json(output/'weights_locked.json',dict(status='locked_before_test_evaluation',weights=locks,
        weight_inputs=source_manifest,test_files_read_for_weight_learning=[],
        primary_protocol=options['primary_protocol'],primary_seed=options['split_seeds'][0],primary_fold=options['primary_fold']))
    return locks


def score_roles(development,query,lock,options):
    fit=np.array(lock['fit_ids'])
    center,scale=np.array(lock['normal_center']),np.array(lock['normal_scale'])
    mappings={m:fit_mapping(development[f'{m}_normal'][fit],options['tail_quantiles']) for m in ('I','G')}
    result={}
    for role in ['normal',*options['conditions']]:
        source=development if role=='normal' and query is development else query
        # Callers pass either validation roles or official-test roles explicitly.
        raw_i,raw_g=source[f'I_{role}'],source[f'G_{role}']
        z=(np.stack([raw_i,raw_g],axis=1)-center)/scale
        result[role]=dict(csrd=source[f'csrd_{role}'],I=raw_i,G=raw_g,
            tail_sum=map_values(raw_i,mappings['I'])[1]+map_values(raw_g,mappings['G'])[1],
            learned=z@np.array([lock['weight_I'],lock['weight_G']]))
    return result


def bootstrap(output,options,records):
    pairs=[]
    for model,arrays in records.items():
        _,groups=np.unique(arrays['scenes'],return_inverse=True)
        ng=groups.max()+1
        draws=np.random.default_rng(options['bootstrap_seed']).integers(ng,size=(options['bootstrap_repeats'],ng))
        for method in ('auto_low_fpr','auto_full_auc'):
            for comparator in ('csrd','I','G','tail_sum'):
                nums,dens=[],[]
                for c in options['conditions']:
                    nums.append(np.bincount(groups,weights=arrays[f'{method}_{c}']-arrays[f'{comparator}_{c}'],minlength=ng))
                    dens.append(np.bincount(groups,weights=arrays[f'{c}_success'],minlength=ng))
                num,den=np.stack(nums),np.stack(dens)
                sample=(num[:,draws].sum(2)/den[:,draws].sum(2)).mean(0)
                lo,hi=np.quantile(sample,[.025,.975])
                pairs.append(dict(model=model,method=method,baseline=comparator,
                    gain=float(np.mean(num.sum(1)/den.sum(1))),low=float(lo),high=float(hi)))
    write_rows(output/'paired.csv',pairs)


def evaluate(output,options,locks):
    """Test score archives are first opened here, after the weight lock is written."""
    assert read_json(output/'weights_locked.json')['status']=='locked_before_test_evaluation'
    lock_sha=sha256_file(output/'weights_locked.json')
    for filename,expected in read_json(output/'weights_locked.json')['weight_inputs'].items():
        assert sha256_file(output/filename)==expected
    source=resolve_path(options['source_run'])
    rows=[]
    primary={}
    checked=0
    for model in options['models']:
        assert sha256_file(source/f'{model}_scores.npz')==read_json(output/f'{model}_development.json')['source_score_sha256']
        model_locks=[r for r in locks if r['model']==model]
        with np.load(output/f'{model}_development.npz',allow_pickle=False) as development,np.load(
                source/f'{model}_scores.npz',allow_pickle=False) as raw:
            query={f'{m}_{r}':raw[f'{old}_{r}'] for m,old in [('csrd','shared'),('I','independent'),('G','constraint_gap')]
                   for r in ['normal',*options['conditions']]}
            primary[model]=dict(scenes=raw['scenes'],**{f'{c}_success':raw[f'{c}_success'] for c in options['conditions']})
            # No validation/official-test acquisition scene may overlap.
            assert not np.intersect1d(development['scenes'],raw['scenes']).size
            saved={}
            for lock in model_locks:
                fit=np.array(lock['fit_ids']);cal=np.array(lock['calibration_ids'])
                center,scale=np.array(lock['normal_center']),np.array(lock['normal_scale'])
                mappings={m:fit_mapping(development[f'{m}_normal'][fit],options['tail_quantiles']) for m in ('I','G')}
                cal_i,cal_g=development['I_normal'][cal],development['G_normal'][cal]
                calz=(np.stack([cal_i,cal_g],axis=1)-center)/scale
                calibration=dict(csrd=development['csrd_normal'][cal],I=cal_i,G=cal_g,
                    tail_sum=map_values(cal_i,mappings['I'])[1]+map_values(cal_g,mappings['G'])[1],
                    learned=calz@np.array([lock['weight_I'],lock['weight_G']]))
                staged=score_roles(development,query,lock,options)
                methods=['csrd','I','G','tail_sum',lock['method']] if lock['method']=='auto_low_fpr' else [lock['method']]
                is_primary=(lock['protocol']==options['primary_protocol'] and lock['seed']==options['split_seeds'][0]
                            and lock['fold']==options['primary_fold'])
                for method in methods:
                    key='learned' if method.startswith('auto_') else method
                    for c in options['conditions']:
                        normal,changed=staged['normal'][key],staged[c][key]
                        eligible=raw[f'{c}_success']
                        stats,hits,_=metrics(normal,changed,calibration[key],eligible,options['target_fpr'])
                        np.testing.assert_allclose(stats['frozen_threshold'],
                            lock['frozen_thresholds'][method]['threshold'],rtol=0,atol=1e-12)
                        rows.append(dict(model=model,seed=lock['seed'],fold=lock['fold'],protocol=lock['protocol'],
                                         method=method,condition=c,**stats))
                        # Independent rank expression and alert recount.
                        selected=changed[eligible];n,m=len(normal),len(selected)
                        auroc=(rankdata(np.r_[normal,selected])[n:].sum()-m*(m+1)/2)/(n*m)
                        np.testing.assert_allclose(auroc,stats['auroc'],atol=1e-12)
                        assert abs(stats['matched_fp_expected']-int(options['target_fpr']*n))<1e-9
                        assert int((normal>stats['frozen_threshold']).sum())==stats['frozen_fp']
                        checked+=1
                        if is_primary:
                            primary[model][f'{method}_{c}']=hits
                            saved[f'{method}_{c}']=changed
                            saved[f'{method}_normal']=normal
            np.savez_compressed(output/f'{model}_primary_test_scores.npz',**saved)
    assert sha256_file(output/'weights_locked.json')==lock_sha
    write_rows(output/'metrics.csv',rows)
    grouped={}
    for r in rows:
        key=tuple(r[k] for k in ('model','seed','fold','protocol','method'))
        grouped.setdefault(key,[]).append(r)
    summary=[]
    for key,items in grouped.items():
        summary.append(dict(zip(('model','seed','fold','protocol','method'),key),
            auroc=float(np.mean([r['auroc'] for r in items])),auroc_all=float(np.mean([r['auroc_all'] for r in items])),
            tpr=float(np.mean([r['matched_hits']/r['n_success'] for r in items])),
            tpr_all=float(np.mean([r['matched_hits_all']/r['n_all'] for r in items])),
            fpr=float(np.mean([r['matched_fp_expected']/r['n_clean'] for r in items])),
            frozen_tpr=float(np.mean([r['frozen_hits']/r['n_success'] for r in items])),
            frozen_fpr=float(np.mean([r['frozen_fp']/r['n_clean'] for r in items]))))
    write_rows(output/'summary.csv',summary)
    bootstrap(output,options,primary)
    save_json(output/'verification.json',dict(status='passed',metric_rows=checked,weight_lock_sha256=lock_sha,
        checks=['all weight locks written before official-test loading','validation/test scene disjointness',
                'rank AUROC','equal expected FPR budget','independent frozen threshold counts','weight lock unchanged during evaluation']))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--fit-only',action='store_true')
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    output=resolve_path(args.run)
    options=load_config(output/'config.yaml')['auto_ig']
    if not args.evaluate_only:
        if (output/'weights_locked.json').exists():raise ValueError('Weights already locked; use --evaluate-only')
        locks=fit_all(output,options)
        finish_run(output,'weights_locked',weight_lock_sha256=sha256_file(output/'weights_locked.json'))
        print('All weights locked without reading official test scores',flush=True)
    if args.fit_only:return
    locks=read_json(output/'weights_locked.json')['weights']
    rows=evaluate(output,options,locks)
    finish_run(output,'evaluation_complete',rows=len(rows))
    for model in options['models']:
        print(model,[(r['method'],round(r['auroc'],4),round(r['tpr'],4)) for r in rows if r['model']==model
              and r['seed']==options['split_seeds'][0] and r['fold']==options['primary_fold']
              and r['protocol']==options['primary_protocol']],flush=True)


if __name__=='__main__':main()
