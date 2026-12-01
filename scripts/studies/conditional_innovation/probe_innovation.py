"""缓存候选的真实像素重放与小规模联合攻击；失败尽早保留，不宣称最终验证。"""
from pathlib import Path
import argparse
import json
import os
import sys
from copy import deepcopy
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r010_conditional_innovation import ConditionalLogitInnovation
from research.r010_conditional_innovation.heteroscedastic import HeteroscedasticInnovation
from research.r010_conditional_innovation.controls import ConfidenceControls
from research.r008_robust_anchor.adaptive import attack_batch
from research.r005_layer_contribution.pool import CandidatePool
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.layer_contribution.run_layer_contribution import consume_candidates,paired_bootstrap


class Family:
    names=['lr',*ConditionalLogitInnovation.modes,*ConfidenceControls.names]
    def __init__(self,model,detector,lr,controls):
        self.model=model;self.detector=detector;self.lr=lr;self.controls=controls;self.device=next(model.parameters()).device
        self.names=['lr',*detector.modes,*controls.names]
    def evaluate(self,images,names=None,classes=None):
        names=self.names if names is None else names
        if names==['lr']:return self.model(images),{'lr':self.lr.score(images)},{}
        logits,aux,raw=self.detector.raw(images,classes)
        controls=self.controls.scores(logits,raw,classes)
        return logits,{n:self.lr.score(images) if n=='lr' else controls[n] if n in controls else self.detector.score_from_raw(raw,n) for n in names},{}


def gradient_check(method,image):
    copied=deepcopy(method).cpu().double();x=image[:1].double().requires_grad_()
    with torch.no_grad():target=(copied.model(x).argmax(1)+1)%copied.classes
    result={};direction=torch.randn(x.shape,generator=torch.Generator().manual_seed(20261036),dtype=x.dtype);direction/=direction.norm()
    modes=['directional','residual_white','predicted_margin']
    if isinstance(copied,HeteroscedasticInnovation):modes+=['conditional_white','conditional_directional']
    for mode in modes:
        gradient=torch.autograd.grad(copied.score(x,target,mode).sum(),x)[0];analytic=float((gradient*direction).sum());checks=[]
        for h in [1e-5,1e-6,1e-7]:
            numeric=(copied.score(x.detach()+h*direction,target,mode).item()-copied.score(x.detach()-h*direction,target,mode).item())/(2*h)
            checks.append({'h':h,'analytic':analytic,'numeric':numeric,'relative_error':abs(numeric-analytic)/max(abs(numeric),abs(analytic),1e-10)})
        if min(v['relative_error'] for v in checks)>1e-3:raise AssertionError('Innovation real gradient failed: '+mode)
        result[mode]=checks
    return result


def run(source,reference,directory,config):
    for p in [source,reference]:
        if json.loads((p/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Source incomplete: '+str(p))
    cfg=config['conditional_innovation'];saved=torch.load(source/'innovation_state.pt',map_location='cpu',weights_only=True)
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Innovation source changed: '+name)
    support=resolve_path(saved['source_support_run'])
    if sha256_file(support/'feature_cache.pt')!=saved['source_cache_sha256'] or sha256_file(support/'support_state.pt')!=saved['source_state_sha256']:
        raise ValueError('Underlying normal feature cache changed')
    exp=Experiment(config,directory)
    if exp.binding!=saved['binding']:raise ValueError('Innovation model/data binding differs')
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Reference asset changed')
    if 'variance_head' in saved['state']:
        method=HeteroscedasticInnovation(exp.model,load_anchor(config).to(exp.device),10,512,cfg['feature_module'],cfg['ridge'],cfg['covariance_shrinkage'],
            variance_hidden=saved['state']['variance_hidden'],log_variance_bound=saved['state']['log_variance_bound']).to(exp.device)
    else:method=ConditionalLogitInnovation(exp.model,load_anchor(config).to(exp.device),10,512,cfg['feature_module'],cfg['ridge'],cfg['covariance_shrinkage']).to(exp.device)
    method.restore(saved['state']);sal_source=resolve_path(config['robust_anchor_study']['source_saliency_run'])
    lr=load_verified_legacy_lr(exp,config,sal_source)
    cache=torch.load(support/'feature_cache.pt',map_location='cpu',weights_only=True)
    controls=ConfidenceControls().to(exp.device)
    with torch.no_grad():
        fit_logits=cache['fit']['logits'].to(exp.device)
        fit_raw=method.raw_from_cache(fit_logits,cache['fit']['auxiliary'].to(exp.device),cache['fit']['features'].to(exp.device))
        controls.fit(fit_logits,fit_raw)
    family=Family(exp.model,method,lr,controls)
    old=np.load(source/'scores.npz');thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    normal_cache=cache['calibration'];control_scores={}
    with torch.no_grad():
        for stage in ['calibration','clean','adversarial']:
            data=cache[stage];z=[data[n].to(exp.device) for n in ['logits','auxiliary','features']]
            control_raw=method.raw_from_cache(*z)
            control_scores[stage]={n:v.cpu().numpy() for n,v in controls.scores(z[0],control_raw).items()}
    for name,value in control_scores['calibration'].items():thresholds[name]=calibrate_threshold(value,config['evaluation']['target_fpr'])
    cp=cache['clean']['logits'].argmax(1).numpy();ap=cache['adversarial']['logits'].argmax(1).numpy();y=cache['clean']['labels'].numpy()
    save_json(directory/'posthoc_confidence_controls.json',{n:detection_metrics(control_scores['clean'][n],control_scores['adversarial'][n],cp,ap,y,thresholds[n]) for n in controls.names})
    save_json(directory/'control_state.json',{'mean':controls.mean.cpu().tolist(),'std':controls.std.cpu().tolist(),
        'source_sha256':sha256_file(ROOT/'research/r010_conditional_innovation/controls.py'),'scope':'posthoc controls fitted on the same8000 normal training rows; normal calibration unchanged'})
    fresh={n:[] for n in family.names}
    with torch.no_grad():
        for start in range(0,len(normal_cache['ids']),config['batch_size']):
            indices=normal_cache['ids'][start:start+config['batch_size']]
            x=torch.stack([exp.data['test'].source[int(i)][0] for i in indices]).to(exp.device)
            logits,values,_=family.evaluate(x)
            if not logits.argmax(1).cpu().eq(normal_cache['logits'][start:start+len(x)].argmax(1)).all():raise ValueError('Normal predictions changed')
            for n,v in values.items():fresh[n].append(v.cpu().numpy())
    differences={}
    for n,parts in fresh.items():
        actual=np.concatenate(parts);previous=control_scores['calibration'][n] if n in controls.names else old[f'calibration__{n}']
        np.testing.assert_allclose(actual,previous,rtol=2e-4,atol=2e-5)
        differences[n]={'max_score_difference':float(np.abs(actual-previous).max()),
            'threshold_boundary_flips':int(((actual>thresholds[n]['threshold'])!=(previous>thresholds[n]['threshold'])).sum())}
    save_json(directory/'forward_replay.json',differences)
    prior=torch.load(reference/'common_pool.pt',map_location='cpu',weights_only=True)
    ids=prior['ids'];original=prior['originals'];labels=prior['labels']
    truth=torch.stack([exp.data['test'].source[int(i)][0] for i in ids]);torch.testing.assert_close(truth,original)
    save_json(directory/'gradient_check.json',gradient_check(method,original))
    inputs=torch.load(sal_source/'evaluation_inputs.pt',map_location='cpu',weights_only=True);warm=inputs['adversarial']['images'][ids.numpy()]
    pool=CandidatePool(original,labels,family.names,thresholds,cfg['probe_attack']['epsilon']);seen=[set() for _ in ids]
    def consume(images,positions):consume_candidates(family,pool,images,positions,seen,config['robust_anchor_study']['pool_batch_size'])
    def persist(phase,name=None,batch=None):
        torch.save({'ids':ids,'originals':original,'labels':labels,'names':family.names,'success':torch.tensor(pool.success),'witnesses':pool.witness},directory/'common_pool.pt')
        save_json(directory/'progress.json',{'pid':os.getpid(),'phase':phase,'method':name,'batch':batch,
            'success_counts':{n:int(pool.success[:,j].sum()) for j,n in enumerate(family.names)},'n':len(ids)})
    consume(original,np.arange(len(ids)));consume(warm,np.arange(len(ids)))
    origins=[sal_source,resolve_path(config['robust_support_study']['source_anchor_run']),resolve_path(config['robust_support_study']['source_guard_run']),
        resolve_path(json.loads((reference/'source_state.json').read_text(encoding='utf-8')).get('pgd_source',str(reference))),reference]
    current=reference;visited=set()
    while current not in visited and (current/'source_state.json').is_file():
        visited.add(current);lineage=json.loads((current/'source_state.json').read_text(encoding='utf-8'))
        parent=lineage.get('pgd_source') or lineage.get('previous_attack_source')
        if parent is None:break
        current=resolve_path(parent);origins.append(current)
    if config.get('conditional_noise',{}).get('source_probe_run'):origins.append(resolve_path(config['conditional_noise']['source_probe_run']))
    for p in dict.fromkeys(origins):
        previous=torch.load(p/'common_pool.pt',map_location='cpu',weights_only=True);torch.testing.assert_close(previous['ids'],ids)
        for j in range(len(previous['names'])):consume(previous['witnesses'][:,j],np.arange(len(ids)))
    persist('retained_reference_witnesses_scored');events=[]
    # This cheap falsification phase uses retained source witnesses, not all source trajectories.
    attack_order=list(getattr(method,'extra_modes',()))+['directional','residual_white','residual_mse','directional_abs','fusion_directional','predicted_margin',
                 'simple_confidence_max','logit_norm_high','margin_low','margin_high','anchor_margin','lr']
    for name in attack_order:
        unresolved=pool.unresolved(name,np.ones(len(ids),dtype=bool));print('Innovation probe',name,len(unresolved),flush=True)
        for start in range(0,len(unresolved),config['robust_anchor_study']['attack_batch_size']):
            selected=unresolved[start:start+config['robust_anchor_study']['attack_batch_size']];persist('attacking',name,start)
            output=attack_batch(family,name,original[selected].to(exp.device),labels[selected].to(exp.device),selected,warm[selected].to(exp.device),thresholds[name],cfg['probe_attack'])
            path=directory/f'candidates_{name}_{start:03d}.pt';torch.save(output,path);consume(output['images'],output['indices'])
            events.append({'method':name,'batch':start,'gradient_steps':output['gradient_steps']});save_json(directory/'attack_events.json',events);persist('batch_complete',name,start)
    verified={}
    with torch.no_grad():
        for j,name in enumerate(family.names):
            x=pool.witness[:,j].to(exp.device);logits,values,_=family.evaluate(x,[name]);score=values[name]
            good=logits.argmax(1).ne(labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=(x-original.to(exp.device)).flatten(1).abs().amax(1).le(cfg['probe_attack']['epsilon']+1e-6)
            good&=torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(score)&x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
            recorded=torch.tensor(pool.success[:,j],device=exp.device)
            if (recorded&~good).any():raise AssertionError('Invalid innovation witness: '+name)
            verified[name]={'success':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'scope':'retained reference witnesses plus3-target40step single-restart cheap development falsification; not full-strength confirmation','methods':verified})
    save_json(directory/'source_state.json',{'ordinary_source':str(source),'state_sha256':sha256_file(source/'innovation_state.pt'),'reference_apgd':str(reference)})
    save_json(directory/'calibration.json',thresholds);persist('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-run',required=True);parser.add_argument('--reference-run',required=True)
    parser.add_argument('--config',default='configs/experiments/studies/conditional_innovation/cifar10_pilot.yaml')
    args=parser.parse_args();config=load_config(args.config);directory=create_run(config,'innovation-image-probe')
    save_json(directory/'worker.json',{'pid':os.getpid()});print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(resolve_path(args.source_run),resolve_path(args.reference_run),directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
