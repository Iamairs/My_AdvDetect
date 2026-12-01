"""在R009冻结普通开发状态上汇总既有攻击，并攻击完整类条件支持分数。"""
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r009_robust_support import RobustFeatureSupport
from research.r008_robust_anchor.adaptive import attack_batch
from research.r005_layer_contribution.pool import CandidatePool
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.layer_contribution.run_layer_contribution import consume_candidates,paired_bootstrap


class Family:
    names=['lr','anchor_margin','distance','relative','class_gap','fusion_relative']
    def __init__(self,model,detector,lr):
        self.model=model;self.detector=detector;self.lr=lr;self.device=next(model.parameters()).device
    def evaluate(self,images,names=None,classes=None):
        names=self.names if names is None else names
        if names==['lr']:return self.model(images),{'lr':self.lr.score(images)},{}
        logits,aux,raw=self.detector.raw(images,classes)
        scores={n:self.lr.score(images) if n=='lr' else self.detector.score_from_raw(raw,n) for n in names}
        return logits,scores,{}


def run(source,directory,config):
    cfg=config['robust_support_study'];sal_source=resolve_path(config['robust_anchor_study']['source_saliency_run'])
    exp=Experiment(config,directory);saved=torch.load(source/'support_state.pt',map_location='cpu',weights_only=True)
    if saved['binding']!=exp.binding:raise ValueError('Support data/model binding changed')
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Support source changed: '+name)
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Anchor weights changed')
    method=RobustFeatureSupport(exp.model,load_anchor(config).to(exp.device),10,cfg['feature_module'],cfg['shrinkage']).to(exp.device)
    method.restore(saved['state']);lr=load_verified_legacy_lr(exp,config,sal_source);family=Family(exp.model,method,lr)
    thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    anchor_source=resolve_path(cfg['source_anchor_run']);guard_source=resolve_path(cfg['source_guard_run'])
    for p in [source,anchor_source,guard_source]:
        if json.loads((p/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Source run not complete: '+str(p))
    reference=torch.load(anchor_source/'common_pool.pt',map_location='cpu',weights_only=True)
    ids=reference['ids'];original=reference['originals'];labels=reference['labels']
    inputs=torch.load(sal_source/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
    if inputs['test']['ids'].tolist()!=list(range(1000)):raise ValueError('Expected fixed development order')
    warm=inputs['adversarial']['images'][ids.numpy()]
    pool=CandidatePool(original,labels,family.names,thresholds,cfg['joint_attack']['epsilon']);seen=[set() for _ in ids]
    def consume(images,positions):consume_candidates(family,pool,images,positions,seen,config['robust_anchor_study']['pool_batch_size'])
    def persist(phase,mode=None,batch=None):
        torch.save({'ids':ids,'originals':original,'labels':labels,'names':family.names,'success':torch.tensor(pool.success),'witnesses':pool.witness},directory/'common_pool.pt')
        save_json(directory/'progress.json',{'pid':os.getpid(),'phase':phase,'method':mode,'batch':batch,
            'success_counts':{n:int(pool.success[:,j].sum()) for j,n in enumerate(family.names)},'n':len(ids)})
    consume(original,np.arange(len(ids)));consume(warm,np.arange(len(ids)))
    for p in [sal_source,anchor_source,guard_source]:
        previous=torch.load(p/'common_pool.pt',map_location='cpu',weights_only=True);torch.testing.assert_close(previous['ids'],ids)
        for j in range(len(previous['names'])):consume(previous['witnesses'][:,j],np.arange(len(ids)))
        pattern='joint_candidates_*.pt' if p==sal_source else 'candidates_*.pt'
        print('Cross-score',p.name,flush=True)
        for path in sorted(p.glob(pattern)):
            archived=torch.load(path,map_location='cpu',weights_only=False);consume(archived['images'],archived['indices'])
            print('Consumed',path.name,flush=True)
    persist('source_candidates_scored');events=[]
    for name in ['fusion_relative','relative','class_gap','distance','anchor_margin','lr']:
        unresolved=pool.unresolved(name,np.ones(len(ids),dtype=bool));print('Joint support',name,len(unresolved),flush=True)
        for start in range(0,len(unresolved),config['robust_anchor_study']['attack_batch_size']):
            selected=unresolved[start:start+config['robust_anchor_study']['attack_batch_size']];persist('attacking',name,start)
            output=attack_batch(family,name,original[selected].to(exp.device),labels[selected].to(exp.device),selected,warm[selected].to(exp.device),thresholds[name],cfg['joint_attack'])
            path=directory/f'candidates_{name}_{start:03d}.pt';torch.save(output,path);consume(output['images'],output['indices'])
            events.append({'method':name,'batch':start,'gradient_steps':output['gradient_steps'],'archive':path.name})
            save_json(directory/'attack_events.json',events);persist('batch_complete',name,start)
    verified={}
    with torch.no_grad():
        for j,name in enumerate(family.names):
            x=pool.witness[:,j].to(exp.device);logits,values,_=family.evaluate(x,[name]);score=values[name]
            good=logits.argmax(1).ne(labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=(x-original.to(exp.device)).flatten(1).abs().amax(1).le(cfg['joint_attack']['epsilon']+1e-6)
            good&=torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(score)&x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
            recorded=torch.tensor(pool.success[:,j],device=exp.device)
            if (recorded&~good).any():raise AssertionError('Invalid retained witness: '+name)
            verified[name]={'success':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'scope':'existing16_development_all9_targets_120steps_2restarts','methods':verified})
    comparisons={n:paired_bootstrap(pool.success[:,family.names.index(n)],pool.success[:,family.names.index(cfg['primary_mode'])],
        config['saliency_study']['bootstrap_repetitions'],20261033) for n in ['lr','anchor_margin','relative']}
    save_json(directory/'paired_comparisons.json',comparisons)
    save_json(directory/'source_state.json',{'ordinary_source':str(source),'state_sha256':sha256_file(source/'support_state.pt')})
    persist('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml')
    directory=create_run(config,'robust-support-joint');save_json(directory/'worker.json',{'pid':os.getpid()})
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
