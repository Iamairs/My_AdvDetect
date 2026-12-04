"""Frozen-classifier CSRD layer selection using unmodified normal images."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/r018_aspect_reference'),str(ROOT/'research/r020_csrd_configuration')]
from fast_qp import CertifiedSimplexQP
from layer_evidence import CASES,MODELS,bootstrap,cached_batches,clean_batches,qp_score,read,table

PROXIES = ('runner_up','hardest_wrong','all_wrong')
NORMAL_METHODS = (*PROXIES,'linear_probe','normal_entropy')


def load_settings(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if 'base_config' in cfg:
        return {**load_settings(ROOT/cfg['base_config']),**cfg}
    return cfg


@torch.inference_mode()
def features(view,batches,device):
    logits,vs = [],[]
    for images in batches:
        output,x = view.capture(images.to(device),view.stages,head=True)
        logits.append(output.cpu().numpy())
        vs.append([*[view.stage_map(x[k]).mean((2,3)).cpu() for k in view.stages],
                   x['head'].flatten(1).cpu()])
    return np.concatenate(logits),[torch.cat(cols) for cols in zip(*vs,strict=True)]


def layer_set(widths,train):
    for width in widths:
        valid = [(i,) for i in range(5) if train[i].shape[1]>=width]
        valid += [v for n in (2,3,4) for v in itertools.combinations(range(4),n)]
        for layers in valid:
            d,r = divmod(width,len(layers))
            dims = tuple(d+(i<r) for i in range(len(layers)))
            name = ''.join('H' if i==4 else str(i+1) for i in layers)
            yield name,width,layers,dims


def pack(values,spec):
    _,width,layers,dims = spec
    return np.concatenate([values[l][...,:d]*np.sqrt(width/(len(layers)*d))
                           for l,d in zip(layers,dims,strict=True)],axis=-1)


def auc(negative,positive):
    return float(roc_auc_score(np.r_[np.zeros(len(negative)),np.ones(len(positive))],np.r_[negative,positive]))


def matched(values,rate):
    return float(np.sort(values)[-1-int(len(values)*rate)])


def stable_entropy(values,edges):
    estimates = []
    for borders in edges:
        counts,_ = np.histogram(values,bins=borders)
        mass = counts[counts>0]/len(values)
        estimates.append(-(mass*np.log(mass)).sum()/np.log(len(borders)-1))
    return float(np.mean(estimates))


def normal_statistics(cube,logits,labels,keep,rate,edges,probes):
    truth = labels[keep]
    scores = cube[keep]
    order = np.argsort(-logits[keep],axis=1,kind='stable')
    pred, runner = order[:,0],order[:,1]
    idx = np.arange(len(keep))
    normal = scores[idx,pred]
    cutoff = matched(normal,rate)
    valid = pred==truth
    if not valid.any():
        raise ValueError('No correctly classified normal images in selection subset')
    pair = scores[valid]
    wrong = np.arange(scores.shape[1]) != truth[valid,None]
    other = pair[wrong].reshape(len(pair),-1)
    candidates = dict(runner_up=scores[idx,runner][valid],hardest_wrong=other.min(axis=1),
                      all_wrong=other.reshape(-1))
    metrics = {name:(float((val>cutoff).mean()),auc(normal,val)) for name,val in candidates.items()}
    return metrics, float((probes[keep]==truth).mean()), stable_entropy(np.log1p(normal.clip(0)),edges), len(pair)


def grouped_subsets(dev,labels,scenes,cfg):
    by_label = {}
    for scene in np.unique(scenes[dev]):
        ids = dev[scenes[dev]==scene]
        values,counts = np.unique(labels[ids],return_counts=True)
        by_label.setdefault(values[np.argmax(counts)],[]).append(ids)
    for fraction in cfg['subset_fractions']:
        for seed in cfg['subset_seeds']:
            rng = np.random.default_rng(seed)
            pieces = []
            for groups in by_label.values():
                order = rng.permutation(len(groups))
                goal = max(1,int(np.ceil(fraction*sum(len(g) for g in groups))))
                reached = 0
                for k in order:
                    pieces.append(groups[k])
                    reached += len(groups[k])
                    if reached>=goal:
                        break
            yield f'{fraction:g}',seed,np.sort(np.concatenate(pieces))


def normal_phase(model,train,clean,train_labels,labels,dev,scenes,logits,refs,cfg):
    classes = logits.shape[1]
    dev_logits,dev_labels = logits[dev],labels[dev]
    local = {i:j for j,i in enumerate(dev.tolist())}
    subsets = [('1',0,np.arange(len(dev)))]
    subsets += [(fraction,seed,np.asarray([local[i] for i in ids]))
                for fraction,seed,ids in grouped_subsets(dev,labels,scenes,cfg)]
    matrices,probes,rows,by_set = {},{},{},{}
    for spec in layer_set(cfg['candidate_widths'],train):
        name,width,*_ = spec
        k = f'{name}/{width}'
        bank = pack([x[refs[k]] for x in train],spec)
        data = pack([x[dev] for x in clean],spec)
        scores,gap = qp_score(bank,np.repeat(data,classes,axis=0),np.tile(np.arange(classes),len(data)),
                              cfg,CertifiedSimplexQP)
        matrices[k] = scores.reshape(len(dev),classes)
        fit = LogisticRegression(C=cfg['probe_c'],max_iter=1000,solver='lbfgs').fit(pack(train,spec),train_labels)
        probes[k] = fit.predict(data)
        by_set[k] = gap
    pred = np.argmax(dev_logits,axis=1)
    ix = np.arange(len(dev))
    edges = {}
    for width in cfg['candidate_widths']:
        true_distribution = [matrix[ix,pred] for k,matrix in matrices.items() if k.endswith(f'/{width}')]
        max_log = float(np.log1p(np.max(true_distribution)))
        edges[width] = [np.linspace(0,max(max_log*1.00001,1e-6),b+1) for b in cfg['entropy_bins']]
    selections = []
    for fraction,seed,keep in subsets:
        for k,cube in matrices.items():
            name,width_str = k.split('/')
            width = int(width_str)
            stats,probe,entropy,n_correct = normal_statistics(
                cube,dev_logits,dev_labels,keep,cfg['target_fpr'],edges[width],probes[k])
            rows[(fraction,seed,k)] = dict(model=model,fraction=fraction,seed=seed,key=k,n=len(keep),
                n_correct=n_correct,probe_accuracy=probe,normal_entropy=entropy,**{
                    f'{name}_{metric}':val for name,values in stats.items()
                    for metric,val in zip(('reject','auc'),values,strict=True)})
        for width in cfg['candidate_widths']:
            choices = [k for k in matrices if k.endswith(f'/{width}')]
            def row(k):
                return rows[(fraction,seed,k)]
            rules = {metric:min(choices,key=lambda k:(-row(k)[f'{metric}_reject'],-row(k)[f'{metric}_auc'],k))
                     for metric in PROXIES}
            rules['linear_probe'] = min(choices,key=lambda k:(-row(k)['probe_accuracy'],k))
            rules['normal_entropy'] = min(choices,key=lambda k:(row(k)['normal_entropy'],k))
            for method,k in rules.items():
                selected = row(k)
                selections.append(dict(model=model,fraction=fraction,seed=seed,width=width,method=method,key=k,
                                       n=selected['n'],n_correct=selected['n_correct']))
    return list(rows.values()),selections,matrices,probes,max(by_set.values())


def evaluate(model,train,all_values,truth,pred,refs,dev,cal,ev,cfg):
    records,dev_stats,scores = [],[],{}
    query_ids = np.r_[dev,cal,ev]
    pos = (pred[0]==truth)&(pred[1:]!=truth)
    counts = (len(dev),len(cal))
    max_gap = 0.
    for spec in layer_set(cfg['candidate_widths'],train):
        name,width,*_ = spec
        k = f'{name}/{width}'
        bank = pack([x[refs[k]] for x in train],spec)
        query = np.concatenate([pack([x[query_ids] for x in values],spec) for values in all_values])
        values,gap = qp_score(bank,query,pred[:,query_ids].reshape(-1),cfg,CertifiedSimplexQP)
        max_gap = max(max_gap,gap)
        score = values.reshape(len(pred),len(query_ids))
        scores[k] = score
        points,cals,test = np.split(score,np.cumsum(counts),axis=1)
        dcut = matched(points[0],cfg['target_fpr'])
        calcut = np.sort(cals[0])[int(np.ceil((len(cal)+1)*(1-cfg['target_fpr'])))-1]
        evalcut = matched(test[0],cfg['target_fpr'])
        for i,case in enumerate(CASES):
            proxy = points[i+1,pos[i,dev]]
            dev_stats.append(dict(model=model,key=k,condition=case,n=len(proxy),
                                  tpr=float((proxy>dcut).mean()),auroc=auc(points[0],proxy)))
            vals = test[i+1,pos[i,ev]]
            records.append(dict(model=model,key=k,condition=case,n_normal=len(ev),n_success=len(vals),
                                auroc=auc(test[0],vals),auroc_all=auc(test[0],test[i+1]),
                                matched_hit=int((vals>evalcut).sum()),matched_fp=int((test[0]>evalcut).sum()),
                                frozen_hit=int((vals>calcut).sum()),frozen_fp=int((test[0]>calcut).sum()),
                                matched_threshold=evalcut,frozen_threshold=calcut))
    return records,dev_stats,scores,max_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_csrd_automatic_layers.yaml')
    cfg = load_settings(ROOT/parser.parse_args().config)
    cfg.setdefault('reference_bank_mode','fixed_original')
    if cfg['reference_bank_mode'] not in ('fixed_original','per_combination'):
        raise ValueError(f"Unknown reference strategy: {cfg['reference_bank_mode']}")
    source,baseline = ROOT/cfg['source_snapshot'],ROOT/cfg['configuration_run']
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()!=cfg['source_commit']:
        raise ValueError('Pinned project source invalid')
    sys.path[:0] = [str(source),str(source/'src')]
    from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
    from research.r002_shared_reference.detector import choose_medoids,fit_transform,transform
    from research.r015_sar_benchmark.comparison import FeatureView

    out = create_run({**cfg,'output_root':str(ROOT/cfg['output_root'])},'mstar-csrd-automatic-layers')
    print(f'RUN_DIR={out}',flush=True)
    try:
        split,audit = [read(baseline/f'{k}.json') for k in ('split','verification')]
        dev,cal,ev = [np.asarray(split[k]) for k in ('development','calibration','evaluation')]
        save_json(out/'split.json',split)
        base,cache,weights = (ROOT/cfg[k] for k in ('dataset','cache','weights'))
        manifest_path = base/'conversion_manifest.json'
        manifest = read(manifest_path)
        bank_manifest = {r['output']:r for r in manifest['records']}
        sets = {s:MstarImages(base/s) for s in ('train','test')}
        test_rows = []
        for split_name,ds in sets.items():
            for p,c in ds.dataset.samples:
                path = Path(p)
                row = bank_manifest[path.relative_to(base).as_posix()]
                if sha256_file(path)!=row['png_sha256'] or ds.classes[c]!=row['class'] or row['model_split']!=split_name:
                    raise ValueError(f'Sample identity differs: {p}')
                if split_name=='test':
                    test_rows.append(row)
        dev_scenes = [r['parent_scene'] for r in test_rows]
        scenes = np.asarray(dev_scenes)
        scene_sets = [set(scenes[ids]) for ids in (dev,cal,ev)]
        if len(set.union(*scene_sets))!=sum(map(len,scene_sets)):
            raise ValueError('Selection, normal calibration or evaluation scenes overlap')
        truth = np.asarray(sets['test'].targets)
        train_labels = np.asarray(sets['train'].targets)
        feature_cfg = yaml.safe_load((source/'configs/experiments/studies/sar_benchmark/'
                                     'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
        torch.set_num_threads(4)
        device = torch.device(cfg['device'])
        fitted, normal_rows, chosen, checks = {},[],[],{}
        for model in MODELS:
            checkpoint = weights/cfg['checkpoints'][model]
            sha = sha256_file(checkpoint)
            if sha!=audit[model]['checkpoint_sha256']:
                raise ValueError(f'Classifier differs: {model}')
            payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
            validate_classifier_dataset(payload,base)
            view = FeatureView(MstarClassifier(payload).to(device).eval(),feature_cfg[model])
            _,raw_train = features(view,clean_batches(sets['train'],cfg['batch_size']),device)
            logits,raw_clean = features(view,clean_batches(sets['test'],cfg['batch_size']),device)
            with threadpool_limits(limits=2):
                transforms = [fit_transform(x,cfg['wide_pca_dim']) for x in raw_train]
                train,clean = [[transform(x,t).numpy() for x,t in zip(split_values,transforms,strict=True)]
                               for split_values in (raw_train,raw_clean)]
                fixed_refs = np.asarray(read(baseline/f'{model}_reference_ids.json')[
                    str(((1,2,3),(32,32,32),cfg['reference_count'],'medoid',0))])
                refs = {}
                for spec in layer_set(cfg['candidate_widths'],train):
                    name,width,*_ = spec
                    k = f'{name}/{width}'
                    if cfg['reference_bank_mode']=='fixed_original':
                        refs[k] = fixed_refs
                        continue
                    fit = pack(train,spec)
                    selected_ids = []
                    for label in np.unique(train_labels):
                        ids = np.flatnonzero(train_labels==label)
                        local = choose_medoids(torch.from_numpy(fit[ids]),cfg['reference_count'],
                                               cfg['seed']+int(label)).numpy()
                        selected_ids.append(ids[local])
                    refs[k] = np.stack(selected_ids)
                rows,selections,matrices,probe,gap = normal_phase(
                    model,train,clean,train_labels,truth,dev,scenes,logits,refs,cfg)
            fitted[model] = (train,clean,logits,refs,transforms)
            normal_rows.extend(rows)
            chosen.extend(selections)
            checks[model] = dict(checkpoint_sha256=sha,max_normal_selection_gap=gap)
            np.savez_compressed(out/f'{model}_normal_selection.npz',ids=dev,labels=truth[dev],logits=logits[dev],
                                **{f'refs__{k}':v for k,v in refs.items()},**{f'score__{k}':v for k,v in matrices.items()},
                                **{f'probe__{k}':v for k,v in probe.items()})
            table(out/'normal_development.csv',normal_rows)
            table(out/'normal_choices.csv',chosen)
            del view
            print(f'{model}: normal-image choices computed',flush=True)
        locked = out/'normal_selection_locked.json'
        save_json(locked,dict(attack_inputs_opened=0,primary=[r for r in chosen if r['fraction']=='1'],
                              normal_choices_sha256=sha256_file(out/'normal_choices.csv')))
        lock_sha = hashlib.sha256(locked.read_bytes()).hexdigest()
        print(f'Normal-only choices frozen: {lock_sha[:12]}',flush=True)
        # Open cached perturbations only after all normal-only selections are written and hashed.
        binding = read(cache/'inputs.json')
        if sha256_file(manifest_path)!=binding['conversion_manifest_sha256'] or len(test_rows)!=len(binding['samples']):
            raise ValueError('Cache manifest mismatch')
        for i,(r,b) in enumerate(zip(test_rows,binding['samples'],strict=True)):
            if (i,r['output'],r['png_sha256'],truth[i])!=(b['id'],b['path'],b['png_sha256'],b['label']):
                raise ValueError(f'Cached row binding differs: {i}')
        base_cfg = yaml.safe_load((baseline/'config.yaml').read_text(encoding='utf-8'))
        verified = read(ROOT/base_cfg['prior_run']/'verification.json')
        test_rows_all,dev_scores = [],[]
        for model in MODELS:
            train,clean,logits,refs,transforms = fitted.pop(model)
            checkpoint = weights/cfg['checkpoints'][model]
            payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
            view = FeatureView(MstarClassifier(payload).to(device).eval(),feature_cfg[model])
            queries,predictions = [clean],[np.argmax(logits,axis=1)]
            for case in CASES:
                path = cache/model/case/'adv_images.npy'
                if sha256_file(path)!=verified['models'][model]['cached_cases'][case]['images_sha256']:
                    raise ValueError(f'Cached bytes differ: {model}/{case}')
                images = np.load(path,allow_pickle=False,mmap_mode='r')
                if images.shape!=(len(truth),1,128,128) or images.dtype!=np.float32:
                    raise ValueError(f'Cached array shape or scale differs: {model}/{case}')
                logits_case,raw = features(view,cached_batches(images,cfg['batch_size']),device)
                predictions.append(np.argmax(logits_case,axis=1))
                queries.append([transform(x,t).numpy() for x,t in zip(raw,transforms,strict=True)])
            predictions = np.stack(predictions)
            with np.load(baseline/f'{model}.npz',allow_pickle=False) as prior:
                if not np.array_equal(predictions,prior['predictions']):
                    raise ValueError('Frozen predictions differ from preceding check')
                with threadpool_limits(limits=2):
                    rows,devs,scores,gap = evaluate(model,train,queries,truth,predictions,refs,dev,cal,ev,cfg)
                delta = np.abs(scores['234/96'][:,len(dev):]-prior['original__score'])
                e = float(delta.max())
                if e>1e-6:
                    raise ValueError(f'Standard CSRD outcome differs: {model}/{e}')
            runner_up = np.argsort(-logits,axis=1,kind='stable')[:,1]
            np.savez_compressed(out/f'{model}_cached_evaluation.npz',predictions=predictions,labels=truth,
                                scenes=scenes,runner_up=runner_up,**scores)
            test_rows_all.extend(rows)
            dev_scores.extend(devs)
            table(out/'evaluation.csv',test_rows_all)
            table(out/'attack_development_ceiling.csv',dev_scores)
            checks[model].update(max_evaluation_gap=gap,baseline_original_score_max_error=e)
            save_json(out/'verification.json',dict(normal_lock_sha256=lock_sha,models=checks))
            del view
            print(f'{model}: all candidate groups independently scored on caches',flush=True)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')


if __name__=='__main__':
    main()
