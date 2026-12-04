"""Compare normalized complementary layer scores with the shared CSRD objective."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/r022_csrd_automatic_layers'),
                str(ROOT/'research/r018_aspect_reference'),str(ROOT/'research/r020_csrd_configuration')]
from fast_qp import CertifiedSimplexQP
from layer_evidence import CASES,MODELS,bootstrap,cached_batches,clean_batches,qp_score,read,table
from run import auc,features,layer_set,load_settings,matched

MODES = ('shared','mean','max','hybrid')


def parse_name(spec):
    return spec[0]


def params(x,quantile):
    log = np.log1p(np.maximum(x,0))
    median,high = np.quantile(log,[.5,quantile],axis=0)
    return median,np.maximum(high-median,1e-6)


def normalize(x,scale):
    return (np.log1p(np.maximum(x,0))-scale[0])/scale[1]


def group_score(individual,shared,layer_scale,joint_scale,mode):
    if mode=='shared':
        return shared
    atom = normalize(individual,layer_scale)
    if mode=='mean':
        return atom.mean(-1)
    peak = atom.max(-1)
    return peak if mode=='max' else np.maximum(peak,normalize(shared,joint_scale))


def required(specs):
    return sorted({(l,d) for _,_,ls,ds in specs for l,d in zip(ls,ds,strict=True)})


def layer_normal(train,clean,refs,atoms,ids,classes,cfg):
    scores,max_gap = {},0.
    for l,d in atoms:
        bank = train[l][refs,:d]
        x = clean[l][ids,:d]
        values,gap = qp_score(bank,np.repeat(x,classes,axis=0),np.tile(np.arange(classes),len(x)),cfg,CertifiedSimplexQP)
        max_gap = max(max_gap,gap)
        scores[l,d] = values.reshape(len(ids),classes)
    return scores,max_gap


def layer_evaluation(train,clean,refs,atoms,ids,pred,cfg):
    scores,max_gap = {},0.
    for l,d in atoms:
        bank = train[l][refs,:d]
        x = np.concatenate([v[l][ids,:d] for v in clean])
        values,gap = qp_score(bank,x,pred[:,ids].reshape(-1),cfg,CertifiedSimplexQP)
        max_gap = max(max_gap,gap)
        scores[l,d] = values.reshape(len(pred),len(ids))
    return scores,max_gap


def greedy(ranked,specs,mode):
    """Forward-floating search with strict improvement at every step."""
    opts = {frozenset(s[2]):parse_name(s) for s in specs if 4 not in s[2]}
    def score(key):
        r = ranked[mode,opts[key]]
        return r['proxy_tpr'], r['proxy_auc']
    now = max((k for k in opts if len(k)==1),key=lambda key:(score(key),opts[key]))
    trace = [opts[now]]
    while True:
        candidates = [k for k in opts if len(k)==len(now)+1 and now<k]
        if not candidates:
            break
        nxt = max(candidates,key=lambda key:(score(key),opts[key]))
        if score(nxt) <= score(now):
            break
        now = nxt
        trace.append(opts[now])
        removals = [k for k in opts if len(k)==len(now)-1 and k<now]
        best = max(removals,key=lambda key:(score(key),opts[key]))
        if score(best)>score(now):
            now = best
            trace.append(opts[now])
    return opts[now],trace


def choose(model,specs,atoms,joint,logits,truth,groups,cfg):
    n = len(truth)
    pred,runner = np.argsort(-logits,axis=1,kind='stable')[:,:2].T
    folds = list(StratifiedGroupKFold(cfg['normal_folds'],shuffle=True,random_state=cfg['seed']).split(
        np.arange(n),truth,groups))
    ix, quantile = np.arange(n),cfg['normal_quantile']
    ranked,normalizations = {},{}
    for spec in specs:
        k,_,layers,dims = spec
        single_scores = np.stack([atoms[l,d] for l,d in zip(layers,dims,strict=True)],axis=2)
        shared = joint[k]
        normalizations[k] = (params(single_scores[ix,pred],quantile),params(shared[ix,pred],quantile))
        by_mode = {m:[] for m in MODES}
        for tr,va in folds:
            s = params(single_scores[tr,pred[tr]],quantile)
            j = params(shared[tr,pred[tr]],quantile)
            valid = va[pred[va]==truth[va]]
            for mode in MODES:
                score = group_score(single_scores,shared,s,j,mode)
                tau = matched(score[tr,pred[tr]],cfg['target_fpr'])
                wrong = np.arange(score.shape[1])!=truth[valid,None]
                hardest = score[valid][wrong].reshape(len(valid),-1).min(1)
                second = score[valid,runner[valid]]
                clean = score[va,pred[va]]
                by_mode[mode].append((float(np.mean([np.mean(second>tau),np.mean(hardest>tau)])),
                                      float(np.mean([auc(clean,second),auc(clean,hardest)])),
                                      float((clean>tau).mean())))
        for mode,values in by_mode.items():
            a,b,c = np.mean(values,axis=0)
            ranked[mode,k] = dict(model=model,mode=mode,layers=k,proxy_tpr=float(a),proxy_auc=float(b),
                                 fold_normal_fpr=float(c))
    locked = {}
    for mode in MODES:
        k,path = greedy(ranked,specs,mode)
        locked[mode] = dict(layers=k,path=path,proxy_tpr=ranked[mode,k]['proxy_tpr'])
    return list(ranked.values()),locked,normalizations


def run_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_csrd_layer_evidence_fusion.yaml')
    args = parser.parse_args()
    cfg = load_settings(ROOT/args.config)
    base_run,source = ROOT/cfg['source_run'],ROOT/cfg['source_snapshot']
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()!=cfg['source_commit']:
        raise ValueError('Pinned source differs')
    sys.path[:0] = [str(source),str(source/'src')]
    from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
    from research.r002_shared_reference.detector import fit_transform,transform
    from research.r015_sar_benchmark.comparison import FeatureView
    out = create_run({**cfg,'output_root':str(ROOT/cfg['output_root'])},'mstar-csrd-layer-evidence-fusion')
    print(f'RUN_DIR={out}',flush=True)
    try:
        split = read(base_run/'split.json')
        dev,cal,ev = [np.asarray(split[k]) for k in ('development','calibration','evaluation')]
        ids = np.r_[cal,ev]
        save_json(out/'split.json',split)
        base,cache,weights = (ROOT/cfg[k] for k in ('dataset','cache','weights'))
        bank_audit = read(base_run/'verification.json')['models']
        dataset = {s:MstarImages(base/s) for s in ('train','test')}
        manifest = read(base/'conversion_manifest.json')
        index = {r['output']:r for r in manifest['records']}
        for ds in dataset.values():
            for path,_ in ds.dataset.samples:
                p = Path(path)
                if sha256_file(p)!=index[p.relative_to(base).as_posix()]['png_sha256']:
                    raise ValueError(f'Data mismatch: {p}')
        scenes = np.asarray([index[Path(path).relative_to(base).as_posix()]['parent_scene']
                             for path,_ in dataset['test'].dataset.samples])
        labels = np.asarray(dataset['test'].targets)
        groups = [set(scenes[x]) for x in (dev,cal,ev)]
        if len(set.union(*groups))!=sum(map(len,groups)):
            raise ValueError('Scene split overlap')
        fcfg = yaml.safe_load((source/'configs/experiments/studies/sar_benchmark/'
                               'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
        torch.set_num_threads(4)
        device = torch.device(cfg['device'])
        state,dev_rows,locked,audit = {},[],{},{}
        for model in MODELS:
            path = weights/cfg['checkpoints'][model]
            sha = sha256_file(path)
            if sha!=bank_audit[model]['checkpoint_sha256']:
                raise ValueError('Checkpoint mismatch')
            payload = torch.load(path,map_location='cpu',weights_only=True)
            validate_classifier_dataset(payload,base)
            view = FeatureView(MstarClassifier(payload).to(device).eval(),fcfg[model])
            _,t = features(view,clean_batches(dataset['train'],cfg['batch_size']),device)
            logits,c = features(view,clean_batches(dataset['test'],cfg['batch_size']),device)
            del view
            with np.load(base_run/f'{model}_normal_selection.npz',allow_pickle=False) as earlier,threadpool_limits(limits=2):
                if not np.array_equal(earlier['ids'],dev) or not np.array_equal(earlier['logits'],logits[dev]):
                    raise ValueError(f'Normal development replay mismatch: {model}')
                refs = earlier['reference_ids']
                transforms = [fit_transform(x,cfg['wide_pca_dim']) for x in t]
                train,clean = [[transform(x,y).numpy() for x,y in zip(raw,transforms,strict=True)] for raw in (t,c)]
                specs = [q for q in layer_set([cfg['total_dims']],train) if 4 not in q[2]]
                atoms = required(specs)
                scores,gap = layer_normal(train,clean,refs,atoms,dev,len(dataset['test'].classes),cfg)
                joint = {q[0]:earlier[f'score__{q[0]}/{q[1]}'] for q in specs}
                rows,choice,normalization = choose(model,specs,scores,joint,logits[dev],labels[dev],scenes[dev],cfg)
            state[model] = (specs,atoms,train,clean,logits,refs,transforms,normalization)
            dev_rows.extend(rows)
            locked[model] = choice
            audit[model] = dict(checkpoint_sha256=sha,normal_max_gap=gap)
            arrays = {f'atom__{l+1}_{d}':v for (l,d),v in scores.items()}
            for k,(layer_scale,shared_scale) in normalization.items():
                arrays[f'normalization_layer__{k}'] = np.stack(layer_scale)
                arrays[f'normalization_joint__{k}'] = np.stack(shared_scale)
            np.savez_compressed(out/f'{model}_normal_atoms.npz',**arrays)
            print(f'{model}: module choices locked in memory {choice}',flush=True)
        table(out/'development.csv',dev_rows)
        lock_file = out/'locked_before_cache.json'
        save_json(lock_file,dict(cache_opened=False,choices=locked))
        digest = hashlib.sha256(lock_file.read_bytes()).hexdigest()
        print(f'Normal-only module lock written: {digest[:12]}',flush=True)
        earlier_cfg = yaml.safe_load((ROOT/cfg['configuration_run']/'config.yaml').read_text(encoding='utf-8'))
        provenance = read(ROOT/earlier_cfg['prior_run']/'verification.json')
        res,paired = [],[]
        for model in MODELS:
            specs,atoms,train,clean,logits,refs,transforms,normalization = state.pop(model)
            path = weights/cfg['checkpoints'][model]
            payload = torch.load(path,map_location='cpu',weights_only=True)
            view = FeatureView(MstarClassifier(payload).to(device).eval(),fcfg[model])
            queries,pred = [clean],[np.argmax(logits,axis=1)]
            for name in CASES:
                file = cache/model/name/'adv_images.npy'
                if sha256_file(file)!=provenance['models'][model]['cached_cases'][name]['images_sha256']:
                    raise ValueError(f'Cache mismatch: {model}/{name}')
                values = np.load(file,allow_pickle=False,mmap_mode='r')
                log,x = features(view,cached_batches(values,cfg['batch_size']),device)
                pred.append(np.argmax(log,axis=1))
                queries.append([transform(a,b).numpy() for a,b in zip(x,transforms,strict=True)])
            del view
            pred = np.stack(pred)
            with np.load(base_run/f'{model}_cached_evaluation.npz',allow_pickle=False) as old,threadpool_limits(limits=2):
                if not np.array_equal(pred,old['predictions']):
                    raise ValueError(f'Frozen predictions changed: {model}')
                atoms_eval,gap = layer_evaluation(train,queries,refs,atoms,ids,pred,cfg)
                final = {}
                for key,width,layers,dims in specs:
                    single = np.stack([atoms_eval[l,d] for l,d in zip(layers,dims,strict=True)],axis=2)
                    shared = old[f'{key}/{width}'][:,len(dev):]
                    for mode in MODES:
                        final[mode,key] = group_score(single,shared,*normalization[key],mode)
            audit[model]['eval_max_gap'] = gap
            masks = (pred[0,ev]==labels[ev])&(pred[1:,ev]!=labels[ev])
            caps = {}
            rate = cfg['target_fpr']
            for (mode,key),scores in final.items():
                clean = scores[0,len(cal):]
                tau = matched(clean,rate)
                freeze = np.sort(scores[0,:len(cal)])[int(np.ceil((len(cal)+1)*(1-rate)))-1]
                caps[mode,key] = tau
                for i,case in enumerate(CASES):
                    vals = scores[i+1,len(cal):][masks[i]]
                    res.append(dict(model=model,mode=mode,layers=key,condition=case,n=len(vals),
                                    matched_hits=int((vals>tau).sum()),frozen_hits=int((vals>freeze).sum()),
                                    matched_fp=int((clean>tau).sum()),frozen_fp=int((clean>freeze).sum()),
                                    auroc=auc(clean,vals),auroc_all=auc(clean,scores[i+1,len(cal):])))
            for mode in MODES:
                key = locked[model][mode]['layers']
                for control,control_key in (('fixed234','234'),('fixed3','3')):
                    for i,case in enumerate(CASES):
                        mask = masks[i]
                        a = final[mode,key][i+1,len(cal):][mask]>caps[mode,key]
                        b = final['shared',control_key][i+1,len(cal):][mask]>caps['shared',control_key]
                        delta = a.astype(float)-b
                        lo,hi = bootstrap(delta,scenes[ev[mask]],cfg['bootstrap_repeats'],cfg['seed'])
                        paired.append(dict(model=model,mode=mode,layers=key,baseline=control,condition=case,n=len(delta),
                                           gained=int((a&~b).sum()),lost=int((b&~a).sum()),delta=delta.mean(),ci_low=lo,ci_high=hi))
            np.savez_compressed(out/f'{model}_scores.npz',pred=pred,labels=labels,scenes=scenes,
                                **{f'{m}__{k}':v for (m,k),v in final.items()})
            table(out/'evaluation.csv',res)
            table(out/'paired.csv',paired)
            save_json(out/'verification.json',dict(normal_lock_sha256=digest,models=audit))
            print(f'{model}: module evaluation complete',flush=True)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')


if __name__=='__main__':
    run_main()
