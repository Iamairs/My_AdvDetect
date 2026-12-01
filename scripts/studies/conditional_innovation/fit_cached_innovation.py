"""只复用已冻结正常特征拟合条件创新量；CPU预筛，不生成新攻击。"""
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
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r010_conditional_innovation import ConditionalLogitInnovation
from scripts.studies.layer_contribution.run_layer_contribution import paired_bootstrap


def run(config,directory):
    torch.set_num_threads(2);cfg=config['conditional_innovation'];source=resolve_path(cfg['source_support_run'])
    if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Support ordinary phase incomplete')
    cached=torch.load(source/'feature_cache.pt',map_location='cpu',weights_only=True)
    original=torch.load(source/'support_state.pt',map_location='cpu',weights_only=True)
    for name,digest in original['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Source implementation changed: '+name)
    method=ConditionalLogitInnovation(classes=10,dimension=cached['fit']['features'].shape[1],feature_module=cfg['feature_module'],
        ridge=cfg['ridge'],shrinkage=cfg['covariance_shrinkage'])
    method.fit(cached['fit']['features'],cached['fit']['logits'])
    with torch.no_grad():
        fitted=method.raw_from_cache(*[cached['fit'][n] for n in ['logits','auxiliary','features']]);method.fit_scales(fitted)
    arrays={};all_scores={};old=np.load(source/'scores.npz')
    with torch.no_grad():
        for stage in ['calibration','clean','adversarial']:
            data=cached[stage];raw=method.raw_from_cache(*[data[n] for n in ['logits','auxiliary','features']])
            scores={n:method.score_from_raw(raw,n).numpy() for n in method.modes};scores['lr']=old[f'{stage}__lr'];all_scores[stage]=scores
            for n,v in scores.items():arrays[f'{stage}__{n}']=v
            np.testing.assert_allclose(scores['anchor_margin'],old[f'{stage}__anchor_margin'],rtol=1e-4,atol=1e-5)
    thresholds={n:calibrate_threshold(v,config['evaluation']['target_fpr']) for n,v in all_scores['calibration'].items()}
    cp=cached['clean']['logits'].argmax(1).numpy();ap=cached['adversarial']['logits'].argmax(1).numpy();y=cached['clean']['labels'].numpy()
    metrics={n:detection_metrics(all_scores['clean'][n],all_scores['adversarial'][n],cp,ap,y,thresholds[n]) for n in thresholds}
    arrays.update(indices=cached['clean']['ids'].numpy(),labels=y,clean_predictions=cp,adv_predictions=ap)
    np.savez_compressed(directory/'scores.npz',**arrays);save_json(directory/'calibration.json',thresholds);save_json(directory/'ordinary_metrics.json',metrics)
    correct=cp==y;wrong=ap!=y;successes={n:(all_scores['adversarial'][n]<=thresholds[n]['threshold'])&wrong for n in thresholds}
    save_json(directory/'ordinary_paired.json',{n:paired_bootstrap(successes[n][correct],successes[cfg['primary_mode']][correct],
        config['saliency_study']['bootstrap_repetitions'],20261035) for n in ['lr','anchor_margin','predicted_margin']})
    with torch.no_grad():predicted=method.predict(cached['clean']['features']);residual=cached['clean']['logits']-predicted
    save_json(directory/'normal_controls.json',{'predicted_classifier_accuracy':float(predicted.argmax(1).eq(cached['clean']['labels']).float().mean()),
        'predicted_weak_agreement':float(predicted.argmax(1).eq(cached['clean']['logits'].argmax(1)).float().mean()),
        'test_logit_regression_mse':float(residual.square().mean()),
        'fit_logit_regression_mse':float((cached['fit']['logits']-method.predict(cached['fit']['features'])).square().mean())})
    torch.save({'state':method.state(),'binding':original['binding'],'anchor_sha256':original['anchor_sha256'],
        'source_support_run':str(source),'source_cache_sha256':sha256_file(source/'feature_cache.pt'),
        'source_state_sha256':sha256_file(source/'support_state.pt'),
        'source_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'research/r010_conditional_innovation/detector.py']}},directory/'innovation_state.pt')
    save_json(directory/'scope.json',{'phase':'CPU cached ordinary development pre-screen','new_images_read':False,'new_attacks_generated':False,
        'input_forward_audit_complete':False,'adaptive_complete':False,'status':'not a verified defense result'})
    for n,v in metrics.items():print(n,{k:v[k] for k in ['auroc_paper_protocol','clean_fpr','joint_success_rate_on_clean_correct']},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/experiments/studies/conditional_innovation/cifar10_pilot.yaml')
    args=parser.parse_args();config=load_config(args.config);directory=create_run(config,'innovation-cache-screen')
    save_json(directory/'worker.json',{'pid':os.getpid()});print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
