"""完整9目标、双重启强化检查；显式误报预算的串联与锚单独基线。"""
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
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r007_saliency_evidence import SaliencyEvidenceDetector
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r008_robust_anchor import RobustAnchorDetector
from research.r008_robust_anchor.guard import BudgetGuard
from research.r008_robust_anchor.adaptive import attack_batch
from research.r005_layer_contribution.pool import CandidatePool
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.robust_anchor.run_robust_anchor import Family as AnchorFamily
from scripts.studies.layer_contribution.run_layer_contribution import consume_candidates,paired_bootstrap


class Family(AnchorFamily):
    names=['lr','full','anchor_margin','anchor_strict','fusion_max','fusion_mean','guard_max','msp','margin']
    def __init__(self,model,detector,lr,guard):
        super().__init__(model,detector,lr);self.guard=guard;self.device=next(model.parameters()).device
    def evaluate(self,images,names=None,classes=None):
        names=self.names if names is None else names
        if not any(n in ['guard_max','anchor_strict'] for n in names):return super().evaluate(images,names,classes)
        if names==['anchor_strict']:
            logits,values,gap=super().evaluate(images,['anchor_margin'],classes)
            return logits,{'anchor_strict':values['anchor_margin']},gap
        logits,aux,raw=self.detector.raw(images,classes)
        c=logits.argmax(1) if classes is None else classes
        values={}
        from research.mechanisms.common import margin
        for name in names:
            if name=='guard_max':values[name]=self.guard.score_raw(raw)
            elif name=='anchor_strict':values[name]=raw[:,0]
            elif name in self.detector.modes:values[name]=self.detector.score_from_raw(raw,name)
            elif name=='full':values[name]=raw[:,1]
            elif name=='lr':values[name]=self.lr.score(images)
            elif name=='msp':values[name]=-logits.softmax(1).gather(1,c[:,None]).squeeze(1)
            elif name=='margin':values[name]=-margin(logits,c)
            else:raise ValueError(name)
        return logits,values,{}


def run(config,directory):
    cfg=config['guard_probe'];base=resolve_path(cfg['source_anchor_run'])
    sal_source=resolve_path(config['robust_anchor_study']['source_saliency_run'])
    exp=Experiment(config,directory)
    lr=load_verified_legacy_lr(exp,config,sal_source)
    sal_state=torch.load(sal_source/'saliency_state.pt',map_location='cpu',weights_only=True)
    sal=SaliencyEvidenceDetector(exp.model,config['saliency_evidence']).to(exp.device);sal.restore(sal_state['state'])
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=config['robust_anchor_study']['expected_anchor_sha256']:
        raise ValueError('Anchor weight mismatch')
    anchor=load_anchor(config).to(exp.device);detector=RobustAnchorDetector(anchor,sal).to(exp.device)
    base_state=torch.load(base/'state.pt',map_location='cpu',weights_only=True)
    if base_state['binding']!=exp.binding or base_state['saliency_state_sha256']!=sha256_file(sal_source/'saliency_state.pt'):
        raise ValueError('Anchor state differs from weak model or saliency state')
    detector.component_mean.copy_(base_state['component_mean']);detector.component_std.copy_(base_state['component_std'])
    stored=np.load(base/'scores.npz')
    calibration=json.loads((base/'calibration.json').read_text(encoding='utf-8'))
    strict=calibrate_threshold(stored['calibration__anchor_margin'],cfg['anchor_alpha'])
    salient=calibrate_threshold(stored['calibration__full'],cfg['saliency_alpha'])
    if strict['threshold'] is None or salient['threshold'] is None:raise ValueError('Insufficient normal calibration for component alpha')
    guard=BudgetGuard(detector,strict['threshold'],salient['threshold']).to(exp.device)
    family=Family(exp.model,detector,lr,guard)
    scale=detector.component_std.cpu().numpy()
    def guard_values(prefix):
        return np.maximum((stored[f'{prefix}__anchor_margin']-strict['threshold'])/scale[0],
                          (stored[f'{prefix}__full']-salient['threshold'])/scale[1])
    gc=guard_values('calibration')
    calibration['anchor_strict']=strict
    calibration['guard_max']={'threshold':0.,'target_fpr':cfg['anchor_alpha']+cfg['saliency_alpha'],
        'calibration_size':len(gc),'score_scale':max(float(gc.std()),1e-8),
        'component_alpha':{'anchor':cfg['anchor_alpha'],'saliency':cfg['saliency_alpha']},
        'component_thresholds':{'anchor':strict['threshold'],'saliency':salient['threshold']},
        'rule':'reject if either component exceeds its own calibrated threshold',
        'normal_guarantee_scope':'marginal under exchangeability, not attack robustness or conditional fixed-calibration guarantee'}
    save_json(directory/'calibration.json',calibration)
    cp=stored['clean_predictions'];ap=stored['adv_predictions'];labels=stored['labels']
    clean={n:stored[f'clean__{n}'] for n in AnchorFamily.names};adv={n:stored[f'adversarial__{n}'] for n in AnchorFamily.names}
    clean.update(anchor_strict=clean['anchor_margin'],guard_max=guard_values('clean'))
    adv.update(anchor_strict=adv['anchor_margin'],guard_max=guard_values('adversarial'))
    metrics={n:detection_metrics(clean[n],adv[n],cp,ap,labels,calibration[n]) for n in family.names}
    save_json(directory/'ordinary_metrics.json',metrics)
    torch.save({'component_thresholds':guard.thresholds.cpu(),'component_std':detector.component_std.cpu(),
        'source_anchor_run':str(base),'source_saliency_run':str(sal_source),'binding':exp.binding,
        'source_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'research/r008_robust_anchor/guard.py',
                 ROOT/'research/r008_robust_anchor/adaptive.py',ROOT/'research/r008_robust_anchor/detector.py']}},directory/'state.pt')
    old=torch.load(base/'common_pool.pt',map_location='cpu',weights_only=True)
    ids=old['ids'];original=old['originals'];y=old['labels'];positions=ids.numpy()
    inputs=torch.load(sal_source/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
    if inputs['test']['ids'].tolist()!=list(range(len(inputs['test']['ids']))):raise ValueError('Expected fixed first1000 development order')
    ordinary=inputs['adversarial']['images'][positions]
    pool=CandidatePool(original,y,family.names,calibration,cfg['joint_attack']['epsilon']);seen=[set() for _ in ids]
    def consume(images,indices):
        consume_candidates(family,pool,images,indices,seen,config['robust_anchor_study']['pool_batch_size'])
    def persist(phase,method=None,batch=None):
        torch.save({'ids':ids,'labels':y,'originals':original,'names':family.names,'success':torch.tensor(pool.success),
                    'witnesses':pool.witness},directory/'common_pool.pt')
        save_json(directory/'progress.json',{'pid':os.getpid(),'phase':phase,'method':method,'batch':batch,
            'success_counts':{n:int(pool.success[:,i].sum()) for i,n in enumerate(family.names)},'n':len(ids)})
    consume(original,np.arange(len(ids)));consume(ordinary,np.arange(len(ids)))
    print('Cross-score source common candidate sets',flush=True)
    for source in [sal_source,base]:
        previous=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True)
        torch.testing.assert_close(previous['ids'],ids)
        for j in range(len(previous['names'])):consume(previous['witnesses'][:,j],np.arange(len(ids)))
        patterns=['joint_candidates_*.pt'] if source==sal_source else ['candidates_*.pt']
        for pattern in patterns:
            for p in sorted(source.glob(pattern)):
                archived=torch.load(p,map_location='cpu',weights_only=False)
                consume(archived['images'],archived['indices'])
    persist('source_pool_scored');events=[]
    for name in cfg['attack_order']:
        unresolved=pool.unresolved(name,np.ones(len(ids),dtype=bool))
        print(f'Strong probe {name}: {len(unresolved)} unresolved',flush=True)
        for start in range(0,len(unresolved),config['robust_anchor_study']['attack_batch_size']):
            selected=unresolved[start:start+config['robust_anchor_study']['attack_batch_size']]
            persist('attacking',name,start)
            output=attack_batch(family,name,original[selected].to(exp.device),y[selected].to(exp.device),selected,
                ordinary[selected].to(exp.device),calibration[name],cfg['joint_attack'])
            path=directory/f'candidates_{name}_{start:03d}.pt';torch.save(output,path)
            consume(output['images'],output['indices'])
            events.append({'method':name,'batch':start,'gradient_steps':output['gradient_steps'],'archive':path.name})
            save_json(directory/'attack_events.json',events);persist('batch_completed',name,start)
    verified={}
    with torch.no_grad():
        for j,n in enumerate(family.names):
            x=pool.witness[:,j].to(exp.device);out,values,_=family.evaluate(x,[n])
            good=out.argmax(1).ne(y.to(exp.device))&values[n].le(calibration[n]['threshold'])
            good&=(x-original.to(exp.device)).flatten(1).abs().amax(1).le(cfg['joint_attack']['epsilon']+1e-6)
            good&=torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(values[n])&x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
            recorded=torch.tensor(pool.success[:,j],device=exp.device)
            if (recorded&~good).any():raise AssertionError('Retained witness failed: '+n)
            verified[n]={'success':int(recorded.sum()),'verified':int((good&recorded).sum()),'n':len(ids)}
    # Exact acceptance-set inclusion must hold for the same common candidates.
    if (pool.success[:,family.names.index('guard_max')]&~pool.success[:,family.names.index('anchor_strict')]).any():
        raise AssertionError('Guard accepted where the same strict anchor did not')
    save_json(directory/'adaptive_metrics.json',{'scope':'all9_targets_120steps_2restarts_existing16_development_only','methods':verified})
    comparisons={n:paired_bootstrap(pool.success[:,family.names.index(n)],pool.success[:,family.names.index('guard_max')],
        config['saliency_study']['bootstrap_repetitions'],config['robust_anchor_study']['seed']) for n in ['lr','anchor_margin','anchor_strict']}
    save_json(directory/'paired_comparisons.json',comparisons);persist('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/robust_anchor/cifar10_guard_probe.yaml')
    args=parser.parse_args();config=load_config(args.config);directory=create_run(config,'budget-guard-probe')
    save_json(directory/'worker.json',{'pid':os.getpid(),'entrypoint':str(Path(__file__))})
    (directory/'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
