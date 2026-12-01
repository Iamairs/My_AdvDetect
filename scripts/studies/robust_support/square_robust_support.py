"""联合APGD后的无梯度Square补充；全错误类代理使用白盒条件评分。"""
from pathlib import Path
import argparse
import inspect
import json
import os
import sys
import numpy as np
import torch
from torchattacks import Square

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r009_robust_support import RobustFeatureSupport
from research.r009_robust_support.square import attack_one
from research.r005_layer_contribution.pool import CandidatePool
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.robust_support.attack_robust_support import Family
from scripts.studies.layer_contribution.run_layer_contribution import consume_candidates,paired_bootstrap


def run(previous,directory,config):
    if json.loads((previous/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Source attack phase incomplete')
    origin=json.loads((previous/'source_state.json').read_text(encoding='utf-8'));ordinary=resolve_path(origin['ordinary_source'])
    if sha256_file(ordinary/'support_state.pt')!=origin['state_sha256']:raise ValueError('Different ordinary source state')
    cfg=config['robust_support_study'];attack=cfg['joint_square'];exp=Experiment(config,directory)
    saved=torch.load(ordinary/'support_state.pt',map_location='cpu',weights_only=True)
    if saved['binding']!=exp.binding:raise ValueError('Model/data binding changed')
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Support source changed: '+name)
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Anchor asset changed')
    method=RobustFeatureSupport(exp.model,load_anchor(config).to(exp.device),10,cfg['feature_module'],cfg['shrinkage']).to(exp.device);method.restore(saved['state'])
    lr=load_verified_legacy_lr(exp,config,resolve_path(config['robust_anchor_study']['source_saliency_run']));family=Family(exp.model,method,lr)
    thresholds=json.loads((ordinary/'calibration.json').read_text(encoding='utf-8'))
    old=torch.load(previous/'common_pool.pt',map_location='cpu',weights_only=True)
    if old['names']!=family.names:raise ValueError('Variant order changed')
    ids=old['ids'];original=old['originals'];labels=old['labels'];pool=CandidatePool(original,labels,family.names,thresholds,attack['epsilon']);seen=[set() for _ in ids]
    def consume(images,positions):consume_candidates(family,pool,images,positions,seen,config['robust_anchor_study']['pool_batch_size'])
    def persist(phase,method=None,index=None):
        torch.save({'ids':ids,'labels':labels,'originals':original,'names':family.names,'success':torch.tensor(pool.success),'witnesses':pool.witness},directory/'common_pool.pt')
        save_json(directory/'progress.json',{'pid':os.getpid(),'phase':phase,'method':method,'index':index,
            'success_counts':{n:int(pool.success[:,j].sum()) for j,n in enumerate(family.names)},'n':len(ids)})
    consume(original,np.arange(len(ids)))
    for j in range(len(family.names)):consume(old['witnesses'][:,j],np.arange(len(ids)))
    if (old['success'].numpy()&~pool.success).any():raise AssertionError('Prior witness not reproduced')
    save_json(directory/'calibration.json',thresholds)
    save_json(directory/'source_state.json',{'ordinary_source':str(ordinary),'state_sha256':origin['state_sha256'],
        'previous_attack_source':str(previous),'previous_pool_sha256':sha256_file(previous/'common_pool.pt')})
    save_json(directory/'attack_implementation.json',{'backend':'torchattacks.Square.attack_single_run',
        'backend_sha256':sha256_file(Path(inspect.getsourcefile(Square))),
        'surrogate_sha256':sha256_file(ROOT/'research/r009_robust_support/square.py'),
        'family_sha256':sha256_file(ROOT/'scripts/studies/robust_support/attack_robust_support.py'),
        'scope':'gradient-free white-box constructed all-wrong-class joint surrogate, not pure deployment black-box or standard AutoAttack',
        'query_budget':'queries counts candidate-input objective calls; counterfactual detector and extra primary evaluations separately recorded; verification excluded',
        'known_validation':'32x32 known linear boundary passed. Installed Square coordinate range excludes bottom/right boundary for patches smaller than image; tiny2x2 mean-boundary toy can fail despite feasibility. No defense claim from this search failure.'})
    events=[];persist('prior_witnesses_verified')
    for name in ['fusion_relative','class_gap','relative','anchor_margin','distance','lr']:
        for index in pool.unresolved(name,np.ones(len(ids),dtype=bool)):
            index=int(index);persist('attacking',name,index)
            output=attack_one(family,name,original[index:index+1].to(exp.device),int(labels[index]),index,thresholds[name],attack)
            path=directory/f'candidates_{name}_{index:03d}.pt';torch.save(output,path);consume(output['images'],output['indices'])
            events.extend([{'method':name,**e} for e in output['events']]);save_json(directory/'attack_events.json',events);persist('sample_complete',name,index)
    metrics={}
    with torch.no_grad():
        for j,name in enumerate(family.names):
            image=pool.witness[:,j].to(exp.device);logits,values,_=family.evaluate(image,[name]);score=values[name]
            good=logits.argmax(1).ne(labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=(image-original.to(exp.device)).flatten(1).abs().amax(1).le(attack['epsilon']+1e-6)
            good&=torch.isfinite(image.flatten(1)).all(1)&torch.isfinite(score)&image.flatten(1).amin(1).ge(0)&image.flatten(1).amax(1).le(1)
            recorded=torch.tensor(pool.success[:,j],device=exp.device)
            if (recorded&~good).any():raise AssertionError('Invalid Square retained witness: '+name)
            metrics[name]={'success':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'scope':'existing16 development; cumulative joint PGD/APGD/gradient-free Square candidates','methods':metrics})
    save_json(directory/'paired_comparisons.json',{n:paired_bootstrap(pool.success[:,family.names.index(n)],pool.success[:,family.names.index(cfg['primary_mode'])],
        config['saliency_study']['bootstrap_repetitions'],20261037) for n in ['lr','anchor_margin','relative']});persist('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    parser.add_argument('--config',default='configs/experiments/studies/robust_support/cifar10_square_probe.yaml')
    args=parser.parse_args();previous=resolve_path(args.run_dir);config=load_config(previous/'config.yaml')
    config['robust_support_study']['joint_square']=load_config(args.config)['robust_support_study']['joint_square']
    directory=create_run(config,'robust-support-square');save_json(directory/'worker.json',{'pid':os.getpid()});print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(previous,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
