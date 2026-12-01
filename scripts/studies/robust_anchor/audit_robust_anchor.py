"""独立重载R008/预算探针权重、原图、阈值和见证；不调用攻击或运行Family。"""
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
from advdetect.evaluation.metrics import calibrate_threshold
from research.r007_saliency_evidence import SaliencyEvidenceDetector
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r008_robust_anchor import RobustAnchorDetector
from research.mechanisms.common import margin
from scripts.common.fetch_robust_anchor import load_anchor


def audit(source,directory,config):
    exp=Experiment(config,directory);probe='guard_probe' in config
    base=resolve_path(config['guard_probe']['source_anchor_run']) if probe else source
    previous=resolve_path(config['robust_anchor_study']['source_saliency_run'])
    state=torch.load(base/'state.pt',map_location='cpu',weights_only=True)
    metadata=json.loads((base/'metadata.json').read_text(encoding='utf-8'))
    checked_sources={}
    for name,digest in metadata['source_files'].items():
        if name.replace('\\','/').startswith(('research/r007_saliency_evidence/','research/r008_robust_anchor/')):
            if sha256_file(ROOT/name)!=digest:raise ValueError('Changed frozen research source: '+name)
            checked_sources[name]=digest
    sal_state=torch.load(previous/'saliency_state.pt',map_location='cpu',weights_only=True)
    if state['binding']!=exp.binding or sal_state['binding']!=exp.binding:raise ValueError('Model/data identities differ')
    if state['saliency_state_sha256']!=sha256_file(previous/'saliency_state.pt'):raise ValueError('Saliency state changed')
    if state['anchor_sha256']!=sha256_file(resolve_path(config['anchor']['checkpoint'])):raise ValueError('Anchor weight changed')
    if state['anchor_sha256']!=config['robust_anchor_study']['expected_anchor_sha256']:raise ValueError('Unexpected anchor asset')
    for name,digest in sal_state['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Changed R007 source: '+name)
    sal=SaliencyEvidenceDetector(exp.model,config['saliency_evidence']).to(exp.device);sal.restore(sal_state['state'])
    detector=RobustAnchorDetector(load_anchor(config).to(exp.device),sal).to(exp.device)
    detector.component_mean.copy_(state['component_mean']);detector.component_std.copy_(state['component_std'])
    lr=load_verified_legacy_lr(exp,config,previous)
    thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    guard_state=torch.load(source/'state.pt',map_location='cpu',weights_only=True) if probe else None
    if probe:
        for name,digest in guard_state['source_hashes'].items():
            if sha256_file(ROOT/name)!=digest:raise ValueError('Changed probe source: '+name)
        if guard_state['binding']!=exp.binding:raise ValueError('Probe binding changed')
        torch.testing.assert_close(guard_state['component_std'],state['component_std'])
    # Independently replay all1000 normal calibration images and raw components.
    cached=state['calibration'];ids=cached['ids'].tolist()
    originals=torch.stack([exp.data['test'].source[int(i)][0] for i in ids])
    labels=torch.tensor([exp.data['test'].source[int(i)][1] for i in ids])
    torch.testing.assert_close(originals,cached['images']);torch.testing.assert_close(labels,cached['labels'])
    raw=[];main_logits=[];aux_logits=[];lr_cal=[]
    with torch.no_grad():
        for begin in range(0,len(ids),config['batch_size']):
            images=originals[begin:begin+config['batch_size']].to(exp.device)
            logits,aux,values=detector.raw(images)
            lr_cal.append(lr.score(images).cpu())
            main_logits.append(logits.cpu());aux_logits.append(aux.cpu());raw.append(values.cpu())
    raw=torch.cat(raw);main_logits=torch.cat(main_logits);aux_logits=torch.cat(aux_logits)
    lr_cal=torch.cat(lr_cal)
    torch.testing.assert_close(raw,cached['raw'],rtol=1e-4,atol=1e-5)
    torch.testing.assert_close(main_logits,cached['logits'],rtol=1e-4,atol=1e-5)
    torch.testing.assert_close(aux_logits,cached['auxiliary'],rtol=1e-4,atol=1e-5)
    stored=np.load(base/'scores.npz')
    np.testing.assert_allclose(raw[:,0],stored['calibration__anchor_margin'],rtol=1e-4,atol=1e-5)
    np.testing.assert_allclose(raw[:,1],stored['calibration__full'],rtol=1e-4,atol=1e-5)
    np.testing.assert_allclose(lr_cal,stored['calibration__lr'],rtol=1e-4,atol=1e-6)
    for name in ['lr','full','anchor_margin','fusion_max','fusion_mean','msp','margin']:
        expected=calibrate_threshold(stored[f'calibration__{name}'],thresholds[name]['target_fpr'])
        if expected['threshold']!=thresholds[name]['threshold']:raise ValueError('Calibration changed: '+name)
    if probe:
        a=calibrate_threshold(stored['calibration__anchor_margin'],config['guard_probe']['anchor_alpha'])
        b=calibrate_threshold(stored['calibration__full'],config['guard_probe']['saliency_alpha'])
        if a['threshold']!=thresholds['anchor_strict']['threshold'] or thresholds['guard_max']['threshold']!=0:
            raise ValueError('Probe threshold changed')
        torch.testing.assert_close(guard_state['component_thresholds'],torch.tensor([a['threshold'],b['threshold']]))
    pool=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True)
    reference=torch.stack([exp.data['test'].source[int(i)][0] for i in pool['ids']])
    true_labels=torch.tensor([exp.data['test'].source[int(i)][1] for i in pool['ids']])
    torch.testing.assert_close(reference,pool['originals']);torch.testing.assert_close(true_labels,pool['labels'])
    epsilon=config['guard_probe']['joint_attack']['epsilon'] if probe else config['robust_anchor_study']['joint_attack']['epsilon']
    verified={};records={}
    with torch.no_grad():
        if not exp.model(reference.to(exp.device)).argmax(1).cpu().eq(true_labels).all():raise ValueError('Original cohort not correct')
        for j,name in enumerate(pool['names']):
            x=pool['witnesses'][:,j].to(exp.device)
            if name=='lr':logits=exp.model(x);score=lr.score(x)
            else:
                logits,aux,values=detector.raw(x);c=logits.argmax(1)
                if name in detector.modes:score=detector.score_from_raw(values,name)
                elif name=='full':score=values[:,1]
                elif name=='anchor_strict':score=values[:,0]
                elif name=='guard_max':score=((values-guard_state['component_thresholds'].to(exp.device))/detector.component_std).amax(1)
                elif name=='msp':score=-logits.softmax(1).gather(1,c[:,None]).squeeze(1)
                elif name=='margin':score=-margin(logits,c)
                else:raise ValueError(name)
            distance=(x-reference.to(exp.device)).flatten(1).abs().amax(1)
            good=logits.argmax(1).ne(true_labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=distance.le(epsilon+1e-6)&torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(score)
            good&=x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
            recorded=pool['success'][:,j].to(exp.device)
            if (recorded&~good).any():raise AssertionError('Invalid recorded witness: '+name)
            verified[name]={'recorded':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(x),'max_linf':float(distance.max())}
            records[name]={'ids':pool['ids'].tolist(),'predictions':logits.argmax(1).cpu().tolist(),
                'scores':score.cpu().tolist(),'threshold':thresholds[name]['threshold'],'valid':good.cpu().tolist()}
            print(name,verified[name],flush=True)
    disagreement=main_logits.argmax(1).ne(aux_logits.argmax(1)).float().numpy()
    binary_cal=calibrate_threshold(disagreement,config['evaluation']['target_fpr'])
    result={'source':str(source),'directory':str(directory),'weights_and_ids_verified':True,'methods':verified,
        'normal_calibration_replay_max_raw_difference':float((raw-cached['raw']).abs().max()),
        'normal_calibration_replay_max_lr_difference':float(np.max(np.abs(lr_cal.numpy()-stored['calibration__lr']))),
        'calibration_simple_disagreement':{'uncalibrated_fpr':float(disagreement.mean()),'calibration':binary_cal},
        'hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [source/'common_pool.pt',source/'calibration.json',base/'state.pt',
             ROOT/'research/r008_robust_anchor/detector.py',ROOT/'scripts/common/fetch_robust_anchor.py',Path(__file__)]},
        'frozen_research_sources_verified':checked_sources}
    save_json(directory/'audit.json',result);save_json(directory/'witness_details.json',records)
    save_json(source/'independent_audit.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml')
    directory=create_run(config,'robust-anchor-audit');print('AUDIT_DIRECTORY='+str(directory),flush=True)
    save_json(directory/'worker.json',{'pid':os.getpid()})
    try:audit(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
