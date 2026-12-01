"""ML-SAFE启发的证据统计开发实验：强LR共同评价、完整高阶输入梯度。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from advdetect.datasets.cifar import IndexedSubset,make_loader,stratified_partition
from advdetect.attacks import build_attack
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.mechanisms.common import StageBackbone,margin
from research.r007_saliency_evidence import SaliencyEvidenceDetector
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r005_layer_contribution.pool import CandidatePool
from research.r005_layer_contribution.attack import attack_batch
from scripts.studies.layer_contribution.run_layer_contribution import paired_bootstrap


class Family:
    names=['lr','amp','pattern','full','normal_joint','normal_max','msp','margin']
    def __init__(self,model,saliency,lr):
        self.model=model;self.saliency=saliency;self.lr=lr

    def evaluate(self,images,names=None,classes=None):
        names=self.names if names is None else names
        values={}
        if any(n in self.saliency.modes for n in names):
            track=torch.is_grad_enabled() and images.requires_grad
            logits,features=self.saliency.features(images,classes,track_input=track)
        else:logits=self.model(images)
        classes=logits.argmax(1) if classes is None else classes
        for name in names:
            if name in self.saliency.modes:values[name]=self.saliency.score_features(features,classes,name)
            elif name=='lr':values[name]=self.lr.score(images)
            elif name=='msp':values[name]=-logits.softmax(1).gather(1,classes[:,None]).squeeze(1)
            elif name=='margin':values[name]=-margin(logits,classes)
            else:raise ValueError(name)
        return logits,values,{}


def subset(source,size,seed,split):
    positions,_=stratified_partition([source.source.targets[i] for i in source.indices],size,seed)
    return IndexedSubset(source.source,[source.indices[i] for i in positions],split)


def collect(saliency,dataset,config,attack=None):
    logits=[];features=[];images=[];labels=[];ids=[]
    for i,(x,y,index) in enumerate(make_loader(dataset,config)):
        x=x.to(saliency.feature_mean.device);y=y.to(x.device)
        if attack is not None:x=attack(x,y)
        output,value=saliency.features(x,track_input=False)
        logits.append(output.cpu());features.append(value.cpu());images.append(x.detach().cpu())
        labels.append(y.cpu());ids.append(index)
        if i%20==0:print(f'Collect {dataset.split} attack={attack is not None}: {min((i+1)*config["batch_size"],len(dataset))}/{len(dataset)}',flush=True)
    return {'logits':torch.cat(logits),'features':torch.cat(features),'images':torch.cat(images),
            'labels':torch.cat(labels),'ids':torch.cat(ids)}


def fit_heads(saliency,clean,adv,selection,selection_adv,config):
    cfg=saliency.cfg;device=saliency.feature_mean.device
    raw=torch.cat([clean['features'],adv['features']]).to(device)
    labels=torch.cat([torch.zeros(len(clean['features'])),torch.ones(len(adv['features']))]).to(device)
    selected=torch.cat([selection['features'],selection_adv['features']]).to(device)
    truth=np.concatenate([np.zeros(len(selection['features'])),np.ones(len(selection_adv['features']))])
    history={};indices={'amp':saliency.amp_indices,'pattern':saliency.pattern_indices,'full':None}
    for name,head in saliency.heads.items():
        x=saliency.normalized(raw).detach();sx=saliency.normalized(selected).detach()
        if indices[name] is not None:x=x[:,indices[name]];sx=sx[:,indices[name]]
        head.requires_grad_(True);optimizer=torch.optim.Adam(head.parameters(),lr=cfg['learning_rate'])
        best=-1;best_state=None;records=[]
        for epoch in range(cfg['epochs']):
            head.train();order=torch.randperm(len(x),device=device)
            for chunk in order.split(cfg['train_batch_size']):
                optimizer.zero_grad(set_to_none=True)
                loss=F.binary_cross_entropy_with_logits(head(x[chunk]).squeeze(1),labels[chunk])
                loss.backward();optimizer.step()
            head.eval()
            with torch.no_grad():auc=roc_auc_score(truth,head(sx).squeeze(1).cpu().numpy())
            records.append({'epoch':epoch+1,'selection_auc':float(auc)})
            if auc>best:best=auc;best_state=deepcopy(head.state_dict());best_epoch=epoch+1
        head.load_state_dict(best_state);head.eval().requires_grad_(False)
        history[name]={'best_epoch':best_epoch,'best_selection_auc':float(best),'history':records}
        print(f'Fit head {name}: best epoch={best_epoch}, selection AUC={best:.5f}',flush=True)
    return history


@torch.no_grad()
def cached_scores(family,cached,config):
    outputs={name:[] for name in family.names}
    device=family.saliency.feature_mean.device
    for begin in range(0,len(cached['ids']),config['batch_size']):
        stop=begin+config['batch_size']
        logits=cached['logits'][begin:stop].to(device);classes=logits.argmax(1)
        features=cached['features'][begin:stop].to(device)
        for name in family.saliency.modes:
            outputs[name].append(family.saliency.score_features(features,classes,name).cpu().numpy())
        outputs['lr'].append(family.lr.score(cached['images'][begin:stop].to(device)).cpu().numpy())
        outputs['msp'].append(-logits.softmax(1).amax(1).cpu().numpy())
        outputs['margin'].append(-margin(logits,classes).cpu().numpy())
    return {k:np.concatenate(v) for k,v in outputs.items()}


def real_gradient_check(saliency,images):
    checked=deepcopy(saliency).cpu().double();checked.view=StageBackbone(checked.model)
    x=images[:1].cpu().double().requires_grad_(True)
    target=(checked.model(x).argmax(1)+1)%checked.cfg['num_classes']
    value=checked.score(x,target,'full');grad=torch.autograd.grad(value.sum(),x)[0]
    direction=torch.randn_like(x);direction/=direction.norm()
    analytic=(grad*direction).sum().item();records=[]
    for h in [1e-4,1e-5,1e-6,1e-7]:
        # Do not use no_grad here: it would choose the inference graph, though values match.
        plus=checked.score(x.detach()+h*direction,target,'full').item()
        minus=checked.score(x.detach()-h*direction,target,'full').item()
        numeric=(plus-minus)/(2*h)
        records.append({'h':h,'analytic':analytic,'numeric':numeric,
                        'relative_error':abs(analytic-numeric)/max(abs(analytic),abs(numeric),1e-8)})
    if min(r['relative_error'] for r in records)>1e-3:raise AssertionError(('High-order input gradient failed',records))
    return records


def prepare(experiment,family,config,directory):
    cfg=config['saliency_study'];saliency=family.saliency
    data=experiment.data;seed=cfg['split_seed']
    normal=subset(data['fit'],cfg['normal_fit'],seed,'normal_fit')
    attack_fit=subset(normal,cfg['attack_fit'],seed+1,'attack_fit')
    selection=subset(data['selection'],cfg['selection'],seed+2,'selection')
    assert not set(normal.indices)&set(selection.indices)
    assert not set(normal.indices)&set(data['calibration'].indices)
    assert not set(selection.indices)&set(data['calibration'].indices)
    manifest={'normal_fit':normal.indices,'attack_fit':attack_fit.indices,'selection':selection.indices,
        'normal_calibration':data['calibration'].indices,'evaluation':data['test'].indices,
        'evaluation_source':'official_test_development_subset','classifier_training_indices':'unknown',
        'remaining_official_test_ids_reserved':list(range(len(data['test'].source)))[len(data['test']):]}
    save_json(directory/'study_splits.json',manifest)
    attack=build_attack(experiment.model,config['attack'])
    fitted=collect(saliency,normal,config)
    profile=saliency.fit_normal(fitted['features'],fitted['logits'].argmax(1),fitted['labels'])
    clean_fit=collect(saliency,attack_fit,config)
    attacked_fit=collect(saliency,attack_fit,config,attack)
    selected=collect(saliency,selection,config)
    selected_adv=collect(saliency,selection,config,attack)
    history=fit_heads(saliency,clean_fit,attacked_fit,selected,selected_adv,config)
    save_json(directory/'fitting.json',{'normal_profile':profile,'heads':history,'scope':cfg['scope']})
    torch.save({'state':saliency.state(),'binding':experiment.binding,'lr_checkpoint_sha256':sha256_file(resolve_path(cfg['lr_checkpoint'])),
        'source_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'research/r007_saliency_evidence/detector.py']}},directory/'saliency_state.pt')
    cached={}
    for split in ['calibration','test']:
        cached[split]=collect(saliency,data[split],config)
    cached['adversarial']=collect(saliency,data['test'],config,attack)
    torch.save(cached,directory/'evaluation_inputs.pt')
    scores={key:cached_scores(family,value,config) for key,value in cached.items()}
    cp=cached['test']['logits'].argmax(1).numpy();y=cached['test']['labels'].numpy()
    ap=cached['adversarial']['logits'].argmax(1).numpy()
    normal_correct=cached['calibration']['logits'].argmax(1).eq(cached['calibration']['labels']).numpy()
    calibrations={name:calibrate_threshold(v[normal_correct],config['evaluation']['target_fpr']) for name,v in scores['calibration'].items()}
    save_json(directory/'calibration.json',calibrations)
    metrics={name:detection_metrics(scores['test'][name],scores['adversarial'][name],cp,ap,y,calibrations[name]) for name in family.names}
    save_json(directory/'ordinary_metrics.json',metrics)
    np.savez_compressed(directory/'scores.npz',**{f'{key}__{mode}':v for key,group in scores.items() for mode,v in group.items()},
        ids=cached['test']['ids'].numpy(),labels=y,clean_predictions=cp,adv_predictions=ap)
    comparisons={}
    correct=cp==y
    for name in family.saliency.modes:
        a=(ap!=y)&(scores['adversarial']['lr']<=calibrations['lr']['threshold'])
        b=(ap!=y)&(scores['adversarial'][name]<=calibrations[name]['threshold'])
        comparisons[name]=paired_bootstrap(a[correct],b[correct],cfg['bootstrap_repetitions'],seed)
    save_json(directory/'paired_ordinary_comparisons.json',{'scope':'exploratory_95pct_not_multiple_comparison_corrected','results':comparisons})
    save_json(directory/'real_gradient_check.json',real_gradient_check(saliency,cached['test']['images']))
    print('Ordinary metrics saved',flush=True)
    return cached,calibrations


def adaptive(family,cached,calibrations,config,directory):
    cfg=config['saliency_study'];sample=cached['test'];device=family.saliency.feature_mean.device
    eligible=torch.where(sample['logits'].argmax(1).eq(sample['labels']))[0].numpy()
    local,_=stratified_partition(sample['labels'].numpy()[eligible],cfg['joint_samples'],cfg['split_seed']+3)
    positions=eligible[local]
    original=sample['images'][positions];labels=sample['labels'][positions];ordinary=cached['adversarial']['images'][positions]
    ids=sample['ids'][positions]
    save_json(directory/'joint_sample_manifest.json',{'ids':ids.tolist(),'positions':positions.tolist(),'n':len(ids),
        'sampling_before_joint_outcomes':True,'scope':'small_development_probe_not_population_robustness'})
    pool=CandidatePool(original,labels,family.names,calibrations,cfg['joint_attack']['epsilon'])
    def consume(images,indices):
        for start in range(0,len(images),cfg['batch_size']):
            block=images[start:start+cfg['batch_size']].to(device)
            with torch.no_grad():logits,values,_=family.evaluate(block)
            pool.consume(block,np.asarray(indices)[start:start+len(block)],logits.argmax(1).cpu().numpy(),
                         {k:v.detach().cpu().numpy() for k,v in values.items()})
    consume(original,np.arange(len(ids)));consume(ordinary,np.arange(len(ids)))
    events=[]
    order=[cfg['primary_mode'],'lr','pattern','normal_max','normal_joint','amp','msp','margin']
    for name in order:
        unresolved=pool.unresolved(name,np.ones(len(ids),dtype=bool))
        if not len(unresolved):
            events.append({'method':name,'status':'already_broken_in_common_pool'});continue
        print(f'Adaptive {name}: {len(unresolved)} remaining',flush=True)
        for start in range(0,len(unresolved),cfg['attack_batch_size']):
            selected=unresolved[start:start+cfg['attack_batch_size']]
            output=attack_batch(family,name,original[selected].to(device),labels[selected].to(device),selected,
                ordinary[selected].to(device),calibrations[name],cfg['joint_attack'])
            path=directory/f'joint_candidates_{name}_{start:03d}.pt'
            torch.save(output,path)
            consume(output['images'],output['indices'])
            events.append({'method':name,'batch':start,'gradient_steps':output['gradient_steps'],'archive':path.name})
            print(f'Adaptive progress {name}: {int(pool.success[:,pool.names.index(name)].sum())}/{len(ids)}',flush=True)
            torch.save({'names':pool.names,'ids':ids,'labels':labels,'originals':original,'success':torch.tensor(pool.success),
                'witnesses':pool.witness},directory/'common_pool.pt')
            save_json(directory/'adaptive_events.json',events)
    # A retained hit must survive a fresh full-batch deployment evaluation.
    verified={}
    with torch.no_grad():
        for i,name in enumerate(pool.names):
            x=pool.witness[:,i].to(device);logits,scores,_=family.evaluate(x,[name])
            valid=logits.argmax(1).ne(labels.to(device))&scores[name].le(calibrations[name]['threshold'])
            valid&=(x-original.to(device)).flatten(1).abs().amax(1).le(cfg['joint_attack']['epsilon']+1e-6)
            if (torch.tensor(pool.success[:,i],device=device)&~valid).any():raise AssertionError(('Retained witness failed',name))
            verified[name]={'found':int(pool.success[:,i].sum()),'verified':int((valid&torch.tensor(pool.success[:,i],device=device)).sum()),'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'scope':'small_development_common_pool_probe','methods':verified})
    return verified


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','prepare','attack'])
    parser.add_argument('--config',default='configs/experiments/studies/saliency_evidence/cifar10_pilot.yaml')
    parser.add_argument('--run-dir');parser.add_argument('--set',dest='overrides',action='append',default=[])
    args=parser.parse_args()
    if args.run_dir:
        directory=resolve_path(args.run_dir);config=load_config(directory/'config.yaml',args.overrides)
    else:
        if args.command=='attack':parser.error('attack requires --run-dir')
        config=load_config(args.config,args.overrides);directory=create_run(config,'saliency-evidence')
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:
        experiment=Experiment(config,directory)
        lr=load_verified_legacy_lr(experiment,config,directory)
        method=SaliencyEvidenceDetector(experiment.model,config['saliency_evidence']).to(experiment.device)
        family=Family(experiment.model,method,lr)
        if args.command in ['run','prepare']:cached,calibrations=prepare(experiment,family,config,directory)
        else:
            saved=torch.load(directory/'saliency_state.pt',map_location='cpu',weights_only=True)
            if saved['binding']!=experiment.binding:raise ValueError('Checkpoint binding mismatch')
            method.restore(saved['state'])
            cached=torch.load(directory/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
            calibrations=json.loads((directory/'calibration.json').read_text(encoding='utf-8'))
        if args.command in ['run','attack']:adaptive(family,cached,calibrations,config,directory)
        finish_run(directory,'complete',scope=config['saliency_study']['scope'])
        print(json.dumps({'directory':str(directory),'status':'complete'},ensure_ascii=False),flush=True)
    except BaseException as exc:
        finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
