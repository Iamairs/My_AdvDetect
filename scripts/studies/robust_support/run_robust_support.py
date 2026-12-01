"""R009正常类条件支持的拟合/普通开发检查；不打开剩余8000测试图。"""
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
from advdetect.datasets.cifar import IndexedSubset,make_loader
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r009_robust_support import RobustFeatureSupport
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.layer_contribution.run_layer_contribution import paired_bootstrap


@torch.no_grad()
def collect(method,images,batch):
    values={k:[] for k in ['logits','auxiliary','features']}
    device=method.centers.device
    for begin in range(0,len(images),batch):
        x=images[begin:begin+batch].to(device);aux,z=method.anchor_features(x)
        for name,value in [('logits',method.model(x)),('auxiliary',aux),('features',z)]:values[name].append(value.cpu())
    return {n:torch.cat(v) for n,v in values.items()}


def gradient_check(method,image):
    copied=deepcopy(method).cpu().double();x=image[:1].double().requires_grad_()
    with torch.no_grad():target=(copied.model(x).argmax(1)+1)%copied.classes
    results={}
    for mode in ['relative','fusion_relative']:
        value=copied.score(x,target,mode);gradient=torch.autograd.grad(value.sum(),x)[0]
        generator=torch.Generator().manual_seed(20261033)
        direction=torch.randn(x.shape,generator=generator,dtype=x.dtype);direction/=direction.norm()
        analytic=float((gradient*direction).sum());checks=[]
        for h in [1e-5,1e-6,1e-7]:
            numeric=(copied.score(x.detach()+h*direction,target,mode).item()-copied.score(x.detach()-h*direction,target,mode).item())/(2*h)
            checks.append({'h':h,'analytic':analytic,'numeric':numeric,'relative_error':abs(numeric-analytic)/max(abs(analytic),abs(numeric),1e-10)})
        if min(c['relative_error'] for c in checks)>1e-3:raise AssertionError('Real support gradient failed: '+mode)
        results[mode]=checks
    return results


def run(config,directory):
    cfg=config['robust_support_study'];anchor_cfg=config['robust_anchor_study']
    exp=Experiment(config,directory);source=resolve_path(anchor_cfg['source_saliency_run'])
    base=resolve_path(cfg['source_anchor_run']);base_state=torch.load(base/'state.pt',map_location='cpu',weights_only=True)
    if base_state['binding']!=exp.binding:raise ValueError('Original classifier/data identity differs')
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=anchor_cfg['expected_anchor_sha256']:raise ValueError('Wrong anchor asset')
    method=RobustFeatureSupport(exp.model,load_anchor(config).to(exp.device),10,cfg['feature_module'],cfg['shrinkage']).to(exp.device)
    splits=json.loads((source/'study_splits.json').read_text(encoding='utf-8'))
    fit_ids=splits['normal_fit'][:cfg['normal_fit']]
    if not set(fit_ids)<=set(exp.data['fit'].indices):raise ValueError('Fit IDs outside training-fit split')
    z=[];labels=[];weak=[];auxiliary=[]
    for i,(x,y,index) in enumerate(make_loader(IndexedSubset(exp.data['fit'].source,fit_ids,'robust_support_fit'),config)):
        with torch.no_grad():
            x=x.to(exp.device);a,features=method.anchor_features(x);weak.append(exp.model(x).cpu());auxiliary.append(a.cpu())
        z.append(features.cpu());labels.append(y)
        if i%50==0:print('Support normal fit',min((i+1)*config['batch_size'],len(fit_ids)),flush=True)
    fitted={'features':torch.cat(z),'labels':torch.cat(labels),'logits':torch.cat(weak),'auxiliary':torch.cat(auxiliary)}
    method.fit(fitted['features'],fitted['labels'])
    with torch.no_grad():
        scale_raw=method.raw_from_features(fitted['logits'].to(exp.device),fitted['auxiliary'].to(exp.device),fitted['features'].to(exp.device))
        method.fit_scales(scale_raw)
    old=torch.load(source/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
    calibration=base_state['calibration'];test=old['test'];adversarial=old['adversarial']
    if calibration['ids'].tolist()!=list(range(1000,2000)) or test['ids'].tolist()!=list(range(1000)):
        raise ValueError('Unexpected fixed development/calibration identities')
    cached={'fit':fitted};arrays={};raw_scores={}
    for name,data in [('calibration',calibration),('clean',test),('adversarial',adversarial)]:
        print('Collect support',name,flush=True);cached[name]=collect(method,data['images'],config['batch_size'])
        cached[name]['ids']=data['ids'];cached[name]['labels']=data['labels']
        if not cached[name]['logits'].argmax(1).eq(data['logits'].argmax(1)).all():raise ValueError('Weak predictions changed')
        with torch.no_grad():
            raw=method.raw_from_features(*[cached[name][key].to(exp.device) for key in ['logits','auxiliary','features']])
            raw_scores[name]={n:method.score_from_raw(raw,n).cpu().numpy() for n in method.modes}
        for n,value in raw_scores[name].items():arrays[f'{name}__{n}']=value
    previous=np.load(base/'scores.npz')
    for name in ['calibration','clean','adversarial']:
        raw_scores[name]['lr']=previous[f'{name}__lr'];arrays[f'{name}__lr']=raw_scores[name]['lr']
        np.testing.assert_allclose(raw_scores[name]['anchor_margin'],previous[f'{name}__anchor_margin'],rtol=1e-4,atol=1e-5)
    thresholds={n:calibrate_threshold(values,config['evaluation']['target_fpr']) for n,values in raw_scores['calibration'].items()}
    cp=cached['clean']['logits'].argmax(1).numpy();ap=cached['adversarial']['logits'].argmax(1).numpy();y=test['labels'].numpy()
    arrays.update(indices=test['ids'].numpy(),labels=y,clean_predictions=cp,adv_predictions=ap)
    np.savez_compressed(directory/'scores.npz',**arrays);torch.save(cached,directory/'feature_cache.pt')
    save_json(directory/'calibration.json',thresholds)
    metrics={n:detection_metrics(raw_scores['clean'][n],raw_scores['adversarial'][n],cp,ap,y,thresholds[n]) for n in thresholds}
    save_json(directory/'ordinary_metrics.json',metrics)
    with torch.no_grad():
        clean_features=cached['clean']['features'].to(exp.device)
        residual=clean_features[:,None,:]-method.centers[None,:,:]
        distances=((residual@method.precision)*residual).sum(-1)
        lda=distances.argmin(1).cpu().numpy()
    aux_prediction=cached['clean']['auxiliary'].argmax(1).numpy()
    save_json(directory/'normal_controls.json',{'weak_accuracy':float((cp==y).mean()),
        'anchor_accuracy':float((aux_prediction==y).mean()),'gaussian_classifier_accuracy':float((lda==y).mean()),
        'weak_anchor_agreement':float((cp==aux_prediction).mean()),'weak_gaussian_agreement':float((cp==lda).mean()),
        'class_gap_interpretation':'negative class margin of the shared-covariance Gaussian classifier, up to fixed positive scale; explicitly a classifier-confidence baseline'})
    correct=cp==y;wrong=ap!=y
    successes={n:(raw_scores['adversarial'][n]<=thresholds[n]['threshold'])&wrong for n in thresholds}
    paired={n:paired_bootstrap(successes[n][correct],successes[cfg['primary_mode']][correct],
        config['saliency_study']['bootstrap_repetitions'],20261033) for n in ['lr','anchor_margin','relative']}
    save_json(directory/'ordinary_paired.json',paired)
    save_json(directory/'study_splits.json',{'fit_source':'train','fit_ids':fit_ids,'calibration_ids':calibration['ids'].tolist(),
        'development_ids':test['ids'].tolist(),'reserved_test_ids':list(range(2000,10000)),
        'baseline_lr':'exact same archived scores and thresholds; anchor forward replay verified here',
        'scope':'development_pilot_not_final_test','method_origin':'known MD/RMD tools in external robust feature space; not original MD or RMD'})
    torch.save({'state':method.state(),'binding':exp.binding,'anchor_sha256':anchor_cfg['expected_anchor_sha256'],
        'source_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'research/r009_robust_support/detector.py']}},directory/'support_state.pt')
    print('Checking real input gradients',flush=True);save_json(directory/'gradient_check.json',gradient_check(method,test['images']))
    save_json(directory/'next_phase.json',{'ordinary_complete':True,'adaptive_complete':False,
        'required':'Cross-score all existing candidate sets and run own full9-target joint attacks before interpreting robustness'})
    for name,value in metrics.items():print(name,{k:value[k] for k in ['auroc_paper_protocol','clean_fpr','joint_success_rate_on_clean_correct']},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/experiments/studies/robust_support/cifar10_pilot.yaml')
    args=parser.parse_args();config=load_config(args.config);directory=create_run(config,'robust-support-ordinary')
    save_json(directory/'worker.json',{'pid':os.getpid()});print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
