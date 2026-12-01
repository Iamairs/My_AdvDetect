"""R009联合PGD完成后的独立APGD补充阶段；不称为标准AutoAttack。"""
from pathlib import Path
import argparse
import inspect
import importlib.metadata
import json
import os
import sys
import numpy as np
import torch
from torchattacks import APGD

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r009_robust_support import RobustFeatureSupport
from research.r009_robust_support.apgd import attack_batch
from research.r005_layer_contribution.pool import CandidatePool
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.robust_support.attack_robust_support import Family
from scripts.studies.layer_contribution.run_layer_contribution import consume_candidates,paired_bootstrap


def run(previous,directory,config):
    if json.loads((previous/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('PGD phase not complete')
    origin=json.loads((previous/'source_state.json').read_text(encoding='utf-8'));source=resolve_path(origin['ordinary_source'])
    if sha256_file(source/'support_state.pt')!=origin['state_sha256']:raise ValueError('PGD used different support state')
    cfg=config['robust_support_study'];attack=cfg['joint_apgd'];exp=Experiment(config,directory)
    saved=torch.load(source/'support_state.pt',map_location='cpu',weights_only=True)
    if saved['binding']!=exp.binding:raise ValueError('Support binding changed')
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Support implementation changed: '+name)
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Anchor weight changed')
    method=RobustFeatureSupport(exp.model,load_anchor(config).to(exp.device),10,cfg['feature_module'],cfg['shrinkage']).to(exp.device);method.restore(saved['state'])
    lr=load_verified_legacy_lr(exp,config,resolve_path(config['robust_anchor_study']['source_saliency_run']))
    family=Family(exp.model,method,lr);thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    old=torch.load(previous/'common_pool.pt',map_location='cpu',weights_only=True)
    if old['names']!=family.names:raise ValueError('Variant order changed')
    ids=old['ids'];original=old['originals'];labels=old['labels'];seen=[set() for _ in ids]
    pool=CandidatePool(original,labels,family.names,thresholds,attack['epsilon'])
    def consume(images,positions):consume_candidates(family,pool,images,positions,seen,config['robust_anchor_study']['pool_batch_size'])
    def persist(phase,name=None,batch=None):
        torch.save({'ids':ids,'originals':original,'labels':labels,'names':family.names,'success':torch.tensor(pool.success),'witnesses':pool.witness},directory/'common_pool.pt')
        save_json(directory/'progress.json',{'pid':os.getpid(),'phase':phase,'method':name,'batch':batch,
            'success_counts':{n:int(pool.success[:,j].sum()) for j,n in enumerate(family.names)},'n':len(ids)})
    consume(original,np.arange(len(ids)))
    for j in range(len(family.names)):consume(old['witnesses'][:,j],np.arange(len(ids)))
    if (old['success'].numpy()&~pool.success).any():raise AssertionError('Prior witness failed before APGD')
    save_json(directory/'calibration.json',thresholds);events=[]
    save_json(directory/'source_state.json',{'ordinary_source':str(source),'state_sha256':origin['state_sha256'],
        'pgd_source':str(previous),'pgd_pool_sha256':sha256_file(previous/'common_pool.pt')})
    save_json(directory/'attack_implementation.json',{'backend':'torchattacks.APGD.attack_single_run','version':importlib.metadata.version('torchattacks'),
        'backend_sha256':sha256_file(Path(inspect.getsourcefile(APGD))),
        'family_sha256':sha256_file(ROOT/'scripts/studies/robust_support/attack_robust_support.py'),
        'surrogate_sha256':sha256_file(ROOT/'research/r009_robust_support/apgd.py'),
        'decision':'min(target class margin / positive scale, (threshold - target-conditioned detector score) / positive scale) > 0',
        'ce_link':'binary logits [0, asinh(conjunction)]; monotone sign-preserving link avoids saturated CE at extreme scores',
        'scope':'custom joint-loss APGD supplement, not standard AutoAttack',
        'archive':'every surrogate forward candidate plus best/best_adv; cross-scored at actual primary argmax'})
    persist('prior_witnesses_verified')
    for name in ['fusion_relative','relative','class_gap','distance','anchor_margin','lr']:
        unresolved=pool.unresolved(name,np.ones(len(ids),dtype=bool));print('APGD',name,len(unresolved),flush=True)
        for start in range(0,len(unresolved),config['robust_anchor_study']['attack_batch_size']):
            selected=unresolved[start:start+config['robust_anchor_study']['attack_batch_size']];persist('attacking',name,start)
            result=attack_batch(family,name,original[selected].to(exp.device),labels[selected].to(exp.device),selected,thresholds[name],attack)
            path=directory/f'candidates_{name}_{start:03d}.pt';torch.save(result,path);consume(result['images'],result['indices'])
            events.extend([{'method':name,'batch':start,**e} for e in result['events']]);save_json(directory/'attack_events.json',events)
            persist('batch_complete',name,start)
    metrics={}
    with torch.no_grad():
        for j,name in enumerate(family.names):
            x=pool.witness[:,j].to(exp.device);logits,values,_=family.evaluate(x,[name]);score=values[name]
            good=logits.argmax(1).ne(labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=(x-original.to(exp.device)).flatten(1).abs().amax(1).le(attack['epsilon']+1e-6)
            good&=torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(score)&x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
            recorded=torch.tensor(pool.success[:,j],device=exp.device)
            if (recorded&~good).any():raise AssertionError('APGD retained witness failed: '+name)
            metrics[name]={'success':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'scope':'existing16 development; previous full-target PGD plus custom joint APGD','methods':metrics})
    save_json(directory/'paired_comparisons.json',{n:paired_bootstrap(pool.success[:,family.names.index(n)],pool.success[:,family.names.index(cfg['primary_mode'])],
        config['saliency_study']['bootstrap_repetitions'],20261034) for n in ['lr','anchor_margin','relative']})
    persist('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();previous=resolve_path(args.run_dir);config=load_config(previous/'config.yaml')
    directory=create_run(config,'robust-support-apgd');save_json(directory/'worker.json',{'pid':os.getpid()})
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(previous,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
