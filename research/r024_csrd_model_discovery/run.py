"""Deploy CSRD using discovered checkpoints, then evaluate on frozen caches."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/r018_aspect_reference'),str(ROOT/'research/r020_csrd_configuration')]
from discover import capture,discover,unique_representations
from fast_qp import CertifiedSimplexQP
from layer_evidence import CASES,MODELS,bootstrap,cached_batches,clean_batches,qp_score,read,table
from sklearn.metrics import roc_auc_score


def config(path):
    c = yaml.safe_load(path.read_text(encoding='utf-8'))
    if 'base_config' in c:
        return {**config(ROOT/c['base_config']),**c}
    return c


def auc(clean,sample):
    return float(roc_auc_score(np.r_[np.zeros(len(clean)),np.ones(len(sample))],np.r_[clean,sample]))


def threshold(x,rate):
    return np.sort(x)[-1-int(rate*len(x))]


def dimensions(width,chosen):
    d,r = divmod(width,len(chosen))
    return tuple(d+(i<r) for i in range(len(chosen)))


def fits(train,width,chosen):
    return all(train[k].shape[1]>=d for k,d in zip(chosen,dimensions(width,chosen),strict=True))


def pack(data,width,chosen):
    return np.concatenate([data[k][...,:d] * np.sqrt(width/(len(chosen)*d))
                           for k,d in zip(chosen,dimensions(width,chosen),strict=True)],axis=-1)


def key(width,chosen):
    return f"{width}/"+'+'.join(f'B{i+1:02}' for i in chosen)


def normal_references(features,train_labels,cfg,medoids):
    packed = np.concatenate([x[:,:min(32,x.shape[1])]/np.sqrt(min(32,x.shape[1]))
                             for x in features],axis=1)
    rows = []
    for label in np.unique(train_labels):
        ids = np.flatnonzero(train_labels==label)
        if len(ids)<cfg['reference_count']:
            raise ValueError(f'Class {label} has fewer reference images than requested')
        lookup = medoids(torch.from_numpy(packed[ids]),cfg['reference_count'],
                         cfg['seed']+int(label)).numpy()
        rows.append(ids[lookup])
    return np.stack(rows)


def search(pool,width,train,assess,cfg):
    candidates = {(i,) for i in pool if fits(train,width,(i,))}
    if not candidates:
        raise ValueError(f'No singleton meets the {width}-dimension budget')
    evaluated = set(candidates)

    def rank(row):
        a,b = assess(width,row)
        return -a,-b,len(row),row

    beam = sorted(candidates,key=rank)[:cfg['beam_width']]
    fronts = [beam]
    for _ in range(2,cfg['max_selected_blocks']+1):
        expanded = {tuple(sorted((*x,i))) for x in beam for i in pool if i not in x}
        valid = {s for s in expanded if fits(train,width,s)}
        if not valid:
            break
        beam = sorted(valid,key=rank)[:cfg['beam_width']]
        evaluated.update(valid)
        fronts.append(beam)
    return min(evaluated,key=rank), fronts, evaluated


def deploy(train,images,ref,labels,logits,scenes,coarse,cfg):
    count = logits.shape[1]
    order = np.argsort(-logits,axis=1,kind='stable')
    pred,runner = order[:,:2].T
    folds = list(StratifiedGroupKFold(cfg['normal_folds'],shuffle=True,random_state=cfg['seed']).split(
        np.arange(len(labels)),labels,scenes))
    decisions,scores,assignments,gaps,diagnostics = {},{},{},{},{}

    def assess(width,chosen):
        item = key(width,chosen)
        if item in scores:
            return scores[item]
        query = pack(images,width,chosen)
        values,gap = qp_score(pack([f[ref] for f in train],width,chosen),
                              np.repeat(query,count,axis=0),np.tile(np.arange(count),len(query)),
                              cfg,CertifiedSimplexQP)
        cube = values.reshape(len(query),count)
        by_fold = []
        for fit,check in folds:
            normal = cube[fit,pred[fit]]
            limit = threshold(normal,cfg['target_fpr'])
            good = check[pred[check]==labels[check]]
            if not len(good):
                raise ValueError('Normal selection fold has no correctly classified samples')
            second = cube[good,runner[good]]
            wrong = np.arange(count)!=labels[good,None]
            hardest = cube[good][wrong].reshape(len(good),-1).min(1)
            neg = cube[check,pred[check]]
            by_fold.append((np.mean([np.mean(second>limit),np.mean(hardest>limit)]),
                            np.mean([auc(neg,second),auc(neg,hardest)]),
                            np.mean(second>limit),np.mean(hardest>limit),np.mean(neg>limit)))
        ans = [float(x) for x in np.mean(by_fold,axis=0)]
        diagnostics[item] = dict(layers=item,dims=width,n_layers=len(chosen),
                                 proxy_tpr=ans[0],proxy_auc=ans[1],runner_reject=ans[2],
                                 hardest_reject=ans[3],fold_normal_fpr=ans[4],qp_gap=gap)
        scores[item] = tuple(ans[:2])
        assignments[item] = cube
        gaps[item] = gap
        return scores[item]

    for width in cfg['candidate_widths']:
        full = tuple(range(len(train)))
        selected,front,visited = search(full,width,train,assess,cfg)
        single = front[0][0]
        if coarse is None:
            decisions[width] = dict(auto=key(width,selected),selected=list(selected),auto_single=key(width,single),
                                    front=[[key(width,r) for r in p] for p in front],searched=len(visited))
            continue
        restricted,coarse_front,coarse_visited = search(coarse,width,train,assess,cfg)
        coarse_fixed = tuple(coarse[1:])
        regular = tuple(int(round((len(full)-1)*p)) for p in (.25,.5,.75))
        if not fits(train,width,regular):
            raise ValueError('Width exceeds automatically depth-spaced representations')
        random_eligible = [g for g in itertools.combinations(full,len(selected)) if fits(train,width,g)]
        controls = {f'random_{s}':random_eligible[np.random.default_rng(s).integers(len(random_eligible))]
                    for s in cfg['random_baseline_seeds']}
        decisions_for_width = dict(auto=selected,auto_single=single,coarse=restricted,
                                   coarse_fixed=coarse_fixed,uniform_depth=regular,**controls)
        # Test every singleton and each beam finalist. Tests after this lock may not alter the chosen set.
        evaluate = {(i,) for i in full if fits(train,width,(i,))}
        evaluate.update([r for part in (*front,*coarse_front) for r in part])
        evaluate.update(decisions_for_width.values())
        decisions_for_width = {role:key(width,combo) for role,combo in decisions_for_width.items()}
        decisions_for_width.update(front=[[key(width,r) for r in p] for p in front],
                                   coarse_front=[[key(width,r) for r in p] for p in coarse_front],
                                   searched=len(visited),searched_coarse=len(coarse_visited))
        decisions[width] = decisions_for_width
        decisions_for_width['evaluation'] = {key(width,r):list(r) for r in sorted(evaluate)}
    return decisions,list(diagnostics.values()),assignments,max(gaps.values())


def map_historical(extracted,paths,aliases):
    result = []
    for parent in paths:
        resolved = aliases.get(parent,parent)
        candidates = [i for i,point in enumerate(extracted)
                      if point.path==resolved or point.path.startswith(resolved+'.')]
        if not candidates:
            raise ValueError(f'Cannot map the historical comparison for {parent}')
        result.append(candidates[-1])
    if len(set(result))!=4:
        raise ValueError('Historical comparison must provide four distinct checkpoints')
    return tuple(sorted(result))


def evaluation(model,train,all_views,labels,preds,ref,dev,cal,ev,scenes,locked,cfg):
    ids = np.r_[dev,cal,ev]
    ndev,ncal = len(dev),len(cal)
    choices = {}
    for width,row in locked.items():
        choices.update({k:(int(width),tuple(v)) for k,v in row['evaluation'].items()})
    score_arrays,rows,dev_rows,gaps = {},[],[],[]
    mask = (preds[0]==labels)&(preds[1:]!=labels)
    for name,(width,chosen) in choices.items():
        q = np.concatenate([pack([x[ids] for x in v],width,chosen) for v in all_views])
        y,gap = qp_score(pack([f[ref] for f in train],width,chosen),q,
                         preds[:,ids].reshape(-1),cfg,CertifiedSimplexQP)
        gaps.append(gap)
        scores = y.reshape(len(preds),len(ids))
        score_arrays[name] = scores
        devcut = threshold(scores[0,:ndev],cfg['target_fpr'])
        calcut = np.sort(scores[0,ndev:ndev+ncal])[int(np.ceil((ncal+1)*(1-cfg['target_fpr'])))-1]
        test = scores[:,ndev+ncal:]
        match = threshold(test[0],cfg['target_fpr'])
        for i,case in enumerate(CASES,1):
            positives = test[i,mask[i-1,ev]]
            development = scores[i,:ndev][mask[i-1,dev]]
            rows.append(dict(model=model,key=name,width=width,n_layers=len(chosen),condition=case,n=len(positives),
                             matched_hits=int((positives>match).sum()),frozen_hits=int((positives>calcut).sum()),
                             matched_fp=int((test[0]>match).sum()),frozen_fp=int((test[0]>calcut).sum()),
                             auroc=auc(test[0],positives),auroc_all=auc(test[0],test[i]),
                             matched_cut=float(match),frozen_cut=float(calcut)))
            dev_rows.append(dict(model=model,key=name,width=width,condition=case,
                                 tpr=float((development>devcut).mean()),auroc=auc(scores[0,:ndev],development)))
    lookup = {(r['key'],r['condition']):r for r in rows}
    pair = []
    for width,selected in locked.items():
        a = selected['auto']
        for role in ('auto_single','coarse','coarse_fixed','uniform_depth'):
            b = selected[role]
            for i,case in enumerate(CASES,1):
                keep = mask[i-1,ev]
                x = score_arrays[a][i,ndev+ncal:][keep]>lookup[a,case]['matched_cut']
                y = score_arrays[b][i,ndev+ncal:][keep]>lookup[b,case]['matched_cut']
                v = x.astype(float)-y
                low,high = bootstrap(v,scenes[ev[keep]],cfg['bootstrap_repeats'],cfg['seed'])
                pair.append(dict(model=model,width=width,condition=case,auto=a,baseline_role=role,baseline=b,
                                 n=len(v),new_hits=int((x&~y).sum()),lost_hits=int((y&~x).sum()),
                                 tpr_delta=float(v.mean()),ci_low=low,ci_high=high))
    return rows,dev_rows,pair,score_arrays,max(gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_csrd_model_discovery.yaml')
    cfg = config(ROOT/parser.parse_args().config)
    prior, snapshot = ROOT/cfg['configuration_run'], ROOT/cfg['source_snapshot']
    if subprocess.check_output(['git','-C',str(snapshot),'rev-parse','HEAD'],text=True).strip()!=cfg['source_commit']:
        raise ValueError('Pinned source differs')
    sys.path[:0] = [str(snapshot),str(snapshot/'src')]
    from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
    from research.r002_shared_reference.detector import choose_medoids,fit_transform,transform
    out = create_run({**cfg,'output_root':str(ROOT/cfg['output_root'])},'mstar-csrd-model-discovery')
    print(f'RUN_DIR={out}',flush=True)
    try:
        base,weights,cache = (ROOT/cfg[k] for k in ('dataset','weights','cache'))
        split = read(prior/'split.json')
        dev,cal,ev = [np.asarray(split[k]) for k in ('development','calibration','evaluation')]
        save_json(out/'split.json',split)
        manifest_file = base/'conversion_manifest.json'
        manifest = read(manifest_file)
        index = {r['output']:r for r in manifest['records']}
        data = {s:MstarImages(base/s) for s in ('train','test')}
        test = []
        scene_train = set()
        for s,ds in data.items():
            for filepath,c in ds.dataset.samples:
                f = Path(filepath)
                row = index[f.relative_to(base).as_posix()]
                if ds.classes[c]!=row['class'] or sha256_file(f)!=row['png_sha256'] or row['model_split']!=s:
                    raise ValueError(f'Image identity differs: {f}')
                if s=='test':
                    test.append(row)
                else:
                    scene_train.add(row['parent_scene'])
        scenes = np.array([r['parent_scene'] for r in test])
        groups = [scene_train,*[set(scenes[k]) for k in (dev,cal,ev)]]
        if len(set.union(*groups))!=sum(map(len,groups)):
            raise ValueError('Reference, selection, calibration or evaluation scenes overlap')
        labels = np.asarray(data['test'].targets)
        train_labels = np.asarray(data['train'].targets)
        nc = len(data['train'].classes)
        device = torch.device(cfg['device'])
        torch.set_num_threads(4)
        examples = torch.stack([data['train'][i][0] for i in range(4)]).to(device)
        audit = read(prior/'verification.json')
        original_cfg = yaml.safe_load((snapshot/'configs/experiments/studies/sar_benchmark/'
                                       'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
        stored,choices,discovery,dev_scores = {},{},{},[]
        for name in (*MODELS,'aconvnet_structure_only'):
            file = weights/(cfg['checkpoints'][name] if name in MODELS else cfg['architecture_probe_checkpoint'])
            digest = sha256_file(file)
            if name in MODELS and digest!=audit[name]['checkpoint_sha256']:
                raise ValueError(f'Checkpoint mismatch: {name}')
            payload = torch.load(file,map_location='cpu',weights_only=True)
            validate_classifier_dataset(payload,base)
            model = MstarClassifier(payload).to(device).eval()
            points = discover(model,examples[:2],nc)
            if points!=discover(model,examples[2:],nc):
                raise ValueError('Independent normal forward passes have different candidate paths')
            discovery[name] = dict(checkpoint_sha256=digest,found=[asdict(x) for x in points])
            if name not in MODELS:
                _, features = capture(model,points,[examples],device)
                discovery[name]['returned_dims'] = [int(x.shape[1]) for x in features]
                del model
                continue
            _, t = capture(model,points,clean_batches(data['train'],cfg['batch_size']),device)
            keep,aliases = unique_representations(points,t)
            points,t = [points[i] for i in keep],[t[i] for i in keep]
            logits,c = capture(model,points,clean_batches(data['test'],cfg['batch_size']),device)
            del model
            with threadpool_limits(limits=2):
                transforms = [fit_transform(x,max(cfg['candidate_widths'])) for x in t]
                train,clean = [[transform(x,v).numpy() for x,v in zip(items,transforms,strict=True)] for items in (t,c)]
                refs = normal_references(train,train_labels,cfg,choose_medoids)
                historical = map_historical(points,original_cfg[name]['stages'],aliases)
                selected,rows,score,gap = deploy(train,[x[dev] for x in clean],refs,labels[dev],logits[dev],scenes[dev],
                                                 historical,cfg)
            stored[name] = (points,train,clean,logits,refs,transforms)
            choices[name] = selected
            discovery[name].update(aliases=aliases,retained=[dict(id=f'B{i+1:02}',dims=int(t[i].shape[1]),**asdict(p))
                             for i,p in enumerate(points)],
                             historical_ids=[f'B{i+1:02}' for i in historical],normal_max_gap=gap)
            dev_scores.extend([dict(model=name,**r) for r in rows])
            np.savez_compressed(out/f'{name}_normal_scores.npz',logits=logits[dev],labels=labels[dev],refs=refs,
                                **score)
            print(f'{name}: {len(points)} unique candidates; choices {[(k,v["auto"]) for k,v in selected.items()]}',flush=True)
        table(out/'normal_search.csv',dev_scores)
        save_json(out/'discovered.json',discovery)
        lock = out/'locked_before_cache.json'
        save_json(lock,dict(cache_opened=False,choices=choices,discovery_hash=sha256_file(out/'discovered.json'),
                            score_hash=sha256_file(out/'normal_search.csv')))
        digest = hashlib.sha256(lock.read_bytes()).hexdigest()
        print(f'All normal-only choices frozen: {digest[:12]}',flush=True)
        bound = read(cache/'inputs.json')
        if sha256_file(manifest_file)!=bound['conversion_manifest_sha256'] or len(test)!=len(bound['samples']):
            raise ValueError('Cache data identity differs')
        for i,(row,item) in enumerate(zip(test,bound['samples'],strict=True)):
            if (i,row['output'],row['png_sha256'],labels[i])!=(item['id'],item['path'],item['png_sha256'],item['label']):
                raise ValueError(f'Cache row differs: {i}')
        prior_cfg = yaml.safe_load((prior/'config.yaml').read_text(encoding='utf-8'))
        old = read(ROOT/prior_cfg['prior_run']/'verification.json')
        scored,dev_actual,pairs = [],[],[]
        for name in MODELS:
            points,train,clean,logits,refs,transforms = stored.pop(name)
            payload = torch.load(weights/cfg['checkpoints'][name],map_location='cpu',weights_only=True)
            model = MstarClassifier(payload).to(device).eval()
            views,preds = [clean],[np.argmax(logits,axis=1)]
            for case in CASES:
                path = cache/name/case/'adv_images.npy'
                if sha256_file(path)!=old['models'][name]['cached_cases'][case]['images_sha256']:
                    raise ValueError(f'Cache differs: {name}/{case}')
                imgs = np.load(path,allow_pickle=False,mmap_mode='r')
                if imgs.shape!=(len(labels),1,128,128) or imgs.dtype!=np.float32:
                    raise ValueError(f'Unexpected cached MSTAR format: {name}/{case}')
                p,x = capture(model,points,cached_batches(imgs,cfg['batch_size']),device)
                views.append([transform(a,b).numpy() for a,b in zip(x,transforms,strict=True)])
                preds.append(np.argmax(p,axis=1))
            del model
            preds = np.stack(preds)
            with np.load(prior/f'{name}.npz',allow_pickle=False) as before:
                if not np.array_equal(preds,before['predictions']):
                    raise ValueError(f'Cached classifier predictions changed: {name}')
            with threadpool_limits(limits=2):
                rows,observed,paired,scores,gap = evaluation(name,train,views,labels,preds,refs,dev,cal,ev,scenes,
                                                             choices[name],cfg)
            scored.extend(rows)
            dev_actual.extend(observed)
            pairs.extend(paired)
            np.savez_compressed(out/f'{name}_evaluation.npz',prediction=preds,labels=labels,scenes=scenes,**scores)
            discovery[name]['evaluation_max_gap'] = gap
            table(out/'evaluation.csv',scored)
            table(out/'cache_development.csv',dev_actual)
            table(out/'paired.csv',pairs)
            save_json(out/'audit.json',dict(lock_sha256=digest,models=discovery))
            print(f'{name}: held-out evaluation stored',flush=True)
    except Exception as exc:
        finish_run(out,'failed',error=str(exc))
        raise
    finish_run(out,'complete')


if __name__=='__main__':
    main()
