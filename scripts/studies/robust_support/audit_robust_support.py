"""R009共同池的独立重载：正常拟合统计、校准像素重放与真实绕过验收。"""
from pathlib import Path
import argparse
import json
import inspect
import sys
import numpy as np
import torch
from torchattacks import APGD,Square

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from advdetect.evaluation.metrics import calibrate_threshold
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r009_robust_support import RobustFeatureSupport
from scripts.common.fetch_robust_anchor import load_anchor


def run(source,directory,config):
    if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Joint source not complete')
    origin=json.loads((source/'source_state.json').read_text(encoding='utf-8'));ordinary=resolve_path(origin['ordinary_source'])
    if (source/'attack_implementation.json').is_file():
        implementation=json.loads((source/'attack_implementation.json').read_text(encoding='utf-8'))
        square=implementation['backend'].startswith('torchattacks.Square')
        checks={'backend_sha256':Path(inspect.getsourcefile(Square if square else APGD)),
                'surrogate_sha256':ROOT/('research/r009_robust_support/square.py' if square else 'research/r009_robust_support/apgd.py'),
                'family_sha256':ROOT/'scripts/studies/robust_support/attack_robust_support.py'}
        for key,path in checks.items():
            if sha256_file(path)!=implementation[key]:raise ValueError('APGD implementation changed: '+key)
    saved=torch.load(ordinary/'support_state.pt',map_location='cpu',weights_only=True)
    if origin['state_sha256']!=sha256_file(ordinary/'support_state.pt'):raise ValueError('Ordinary state changed')
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Support implementation changed: '+name)
    exp=Experiment(config,directory);cfg=config['robust_support_study']
    if saved['binding']!=exp.binding:raise ValueError('Classifier/data identity differs')
    if saved['anchor_sha256']!=sha256_file(resolve_path(config['anchor']['checkpoint'])):raise ValueError('Wrong anchor asset')
    method=RobustFeatureSupport(exp.model,load_anchor(config).to(exp.device),10,cfg['feature_module'],cfg['shrinkage']).to(exp.device);method.restore(saved['state'])
    lr=load_verified_legacy_lr(exp,config,resolve_path(config['robust_anchor_study']['source_saliency_run']))
    cached=torch.load(ordinary/'feature_cache.pt',map_location='cpu',weights_only=True)
    split=json.loads((ordinary/'study_splits.json').read_text(encoding='utf-8'))
    fit_ids=split['fit_ids'];fit_labels=torch.tensor([exp.data['fit'].source[int(i)][1] for i in fit_ids])
    if not set(fit_ids)<=set(exp.data['fit'].indices):raise ValueError('Fit IDs outside train-fit')
    torch.testing.assert_close(fit_labels,cached['fit']['labels'])
    rebuilt=RobustFeatureSupport(exp.model,method.anchor,10,cfg['feature_module'],cfg['shrinkage']).to(exp.device)
    rebuilt.fit(cached['fit']['features'],fit_labels)
    with torch.no_grad():
        values=rebuilt.raw_from_features(*[cached['fit'][n].to(exp.device) for n in ['logits','auxiliary','features']]);rebuilt.fit_scales(values)
    for name,value in saved['state']['buffers'].items():torch.testing.assert_close(dict(rebuilt.named_buffers())[name].cpu(),value)
    positions=list(range(8))+list(range(len(fit_ids)-8,len(fit_ids)))
    x=torch.stack([exp.data['fit'].source[int(fit_ids[i])][0] for i in positions]).to(exp.device)
    with torch.no_grad():_,features=method.anchor_features(x)
    torch.testing.assert_close(features.cpu(),cached['fit']['features'][positions],rtol=1e-4,atol=1e-5)
    thresholds=json.loads((ordinary/'calibration.json').read_text(encoding='utf-8'));stored=np.load(ordinary/'scores.npz')
    ids=split['calibration_ids'];cal_scores={n:[] for n in [*method.modes,'lr']}
    replayed={n:[] for n in ['logits','auxiliary','features']}
    with torch.no_grad():
        for start in range(0,len(ids),config['batch_size']):
            image=torch.stack([exp.data['test'].source[int(i)][0] for i in ids[start:start+config['batch_size']]]).to(exp.device)
            # Match original collection order, then separate network replay from head batch shape.
            aux,features=method.anchor_features(image);logits=exp.model(image)
            raw=method.raw_from_features(logits,aux,features)
            for name,value in [('logits',logits),('auxiliary',aux),('features',features)]:replayed[name].append(value.cpu())
            for name in method.modes:cal_scores[name].append(method.score_from_raw(raw,name).cpu().numpy())
            cal_scores['lr'].append(lr.score(image).cpu().numpy())
    replayed={n:torch.cat(v) for n,v in replayed.items()}
    for name,value in replayed.items():torch.testing.assert_close(value,cached['calibration'][name],rtol=1e-4,atol=1e-5)
    with torch.no_grad():
        # Original ordinary script scored the concatenated feature matrix in one1000-row head call.
        original_context=method.raw_from_features(*[cached['calibration'][n].to(exp.device) for n in ['logits','auxiliary','features']])
        fresh_context=method.raw_from_features(*[replayed[n].to(exp.device) for n in ['logits','auxiliary','features']])
    calibration_audit={}
    for name,parts in cal_scores.items():
        actual=np.concatenate(parts);previous=stored[f'calibration__{name}']
        if name=='lr':np.testing.assert_allclose(actual,previous,rtol=1e-4,atol=1e-5)
        else:
            original_head=method.score_from_raw(original_context,name).cpu().numpy()
            fresh_head=method.score_from_raw(fresh_context,name).cpu().numpy()
            np.testing.assert_allclose(original_head,previous,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(fresh_head,original_head,rtol=1e-4,atol=1e-5)
        expected=calibrate_threshold(previous,thresholds[name]['target_fpr'])
        if expected['threshold']!=thresholds[name]['threshold']:raise ValueError('Calibrated threshold changed: '+name)
        tau=thresholds[name]['threshold']
        calibration_audit[name]={'max_score_difference':float(np.abs(actual-previous).max()),
            'boundary_decision_differences':int(((actual>tau)!=(previous>tau)).sum()),'actual_calibration_fpr':float((actual>tau).mean())}
        if name!='lr':calibration_audit[name].update(original_context_max_difference=float(np.abs(original_head-previous).max()),
            fresh_network_same_head_context_max_difference=float(np.abs(fresh_head-original_head).max()))
    pool=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True)
    reference=torch.stack([exp.data['test'].source[int(i)][0] for i in pool['ids']])
    labels=torch.tensor([exp.data['test'].source[int(i)][1] for i in pool['ids']])
    torch.testing.assert_close(reference,pool['originals']);torch.testing.assert_close(labels,pool['labels'])
    epsilon=cfg['joint_attack']['epsilon'];verified={};details={}
    with torch.no_grad():
        if not exp.model(reference.to(exp.device)).argmax(1).cpu().eq(labels).all():raise ValueError('Original cohort not correct')
        for j,name in enumerate(pool['names']):
            image=pool['witnesses'][:,j].to(exp.device)
            if name=='lr':logits=exp.model(image);score=lr.score(image)
            else:
                logits,aux,raw=method.raw(image);score=method.score_from_raw(raw,name)
            distance=(image-reference.to(exp.device)).flatten(1).abs().amax(1)
            good=logits.argmax(1).ne(labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=distance.le(epsilon+1e-6)&torch.isfinite(image.flatten(1)).all(1)&torch.isfinite(score)
            good&=image.flatten(1).amin(1).ge(0)&image.flatten(1).amax(1).le(1)
            recorded=pool['success'][:,j].to(exp.device)
            if (recorded&~good).any():raise AssertionError('Retained support witness failed: '+name)
            verified[name]={'recorded':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(image),'max_linf':float(distance.max())}
            details[name]={'scores':score.cpu().tolist(),'predictions':logits.argmax(1).cpu().tolist(),'threshold':thresholds[name]['threshold'],'valid':good.cpu().tolist()}
            print(name,verified[name],flush=True)
    result={'source':str(source),'ordinary_source':str(ordinary),'directory':str(directory),'methods':verified,
        'fit_statistics_rebuilt':True,'sampled_fit_features_replayed':len(positions),'calibration':calibration_audit,
        'calibration_network_replay_max_differences':{n:float((v-cached['calibration'][n]).abs().max()) for n,v in replayed.items()},
        'batch_context_note':'original calibration heads used1000 cached rows; deployment/audit uses16. Original head context and fresh network parity are independently verified, without widening their tolerances. Deployment differences and boundary decisions are disclosed; every retained witness must pass actual deployment scoring.',
        'pool_sha256':sha256_file(source/'common_pool.pt'),'state_sha256':origin['state_sha256'],
        'audit_sha256':sha256_file(Path(__file__)),'scope':'independent replay of recorded witnesses; no guarantee that unbroken examples are robust'}
    save_json(directory/'audit.json',result);save_json(directory/'witness_details.json',details);save_json(source/'independent_audit.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml')
    directory=create_run(config,'robust-support-audit');print('AUDIT_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
