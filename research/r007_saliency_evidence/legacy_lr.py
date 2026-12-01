"""仅为指定历史LR资产提供可审计前向一致性桥接，不放宽公共加载器。"""
from pathlib import Path
import csv
import json

import numpy as np
import torch

from advdetect.detectors.factory import build_detector
from advdetect.datasets.cifar import make_loader
from advdetect.utils.artifacts import sha256_file,save_json
from advdetect.utils.config import resolve_path


@torch.no_grad()
def load_verified_legacy_lr(experiment,config,directory):
    cfg=config['saliency_study'];checkpoint=resolve_path(cfg['lr_checkpoint'])
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    expected=cfg['legacy_code_bindings']
    current=experiment.binding;legacy=payload['binding']
    mismatches={k for k in current if current[k]!=legacy.get(k)}
    allowed={'classifier_code_sha256','detector_code_sha256'}
    if not mismatches<=allowed or any(legacy[k]!=v for k,v in expected.items()):
        raise ValueError('This LR checkpoint is outside the explicitly identified legacy asset')
    if payload['config']!=config['detector']:raise ValueError('LR detector configuration differs')
    source=resolve_path(cfg['lr_historical_evaluation'])
    archive_cal=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    digest=sha256_file(checkpoint)
    if archive_cal['detector_sha256']!=digest:raise ValueError('Historical scores belong to another LR checkpoint')
    if archive_cal['calibration_indices_sha256']!=current['calibration_indices_sha256']:
        raise ValueError('Historical calibration identities differ')
    detector=build_detector(experiment.model,payload['config'],experiment.device)
    detector.restore(payload['state'])
    sources={p.name:sha256_file(p) for p in [source/'scores.npz',source/'calibration_scores.csv',source/'attack_cache.json']}
    cache_info=json.loads((source/'attack_cache.json').read_text(encoding='utf-8'))
    sources['attack_cache_content']=sha256_file(resolve_path(cache_info['path']))
    audit_path=directory/'baseline_lr_forward_audit.json'
    if audit_path.is_file():
        audit=json.loads(audit_path.read_text(encoding='utf-8'))
        if audit.get('verified') and audit['current_binding']==current and audit['checkpoint_sha256']==digest and audit['source_hashes']==sources:
            print('Reused exact LR forward-parity audit',flush=True);return detector
    if cache_info['binding']['classifier_sha256']!=current['classifier_sha256'] or cache_info['binding']['attack']!=config['attack']:
        raise ValueError('Historical attack source/configuration differs')
    cache=torch.load(cache_info['path'],map_location='cpu',weights_only=True,mmap=True)
    if cache['binding']!=cache_info['binding']:raise ValueError('Historical attack cache binding mismatch')
    scores=np.load(source/'scores.npz');positions={int(v):i for i,v in enumerate(cache['indices'])}
    with (source/'calibration_scores.csv').open(encoding='utf-8-sig',newline='') as h:
        calibration={int(r['sample_id']):r for r in csv.DictReader(h)}
    reports={};max_batch_context_drift=0.
    for split in ['calibration','test']:
        errors=[];tested=0
        for images,labels,ids in make_loader(experiment.data[split],config):
            logits=experiment.model(images.to(experiment.device));value=detector.score(images.to(experiment.device)).cpu().numpy()
            if split=='calibration':
                expected_values=np.array([float(calibration[int(i)]['score']) for i in ids])
                expected_pred=np.array([int(calibration[int(i)]['prediction']) for i in ids])
            else:
                ix=[positions[int(i)] for i in ids]
                torch.testing.assert_close(cache['clean_images'][ix],images,rtol=0,atol=0)
                expected_values=scores['clean_scores'][ix];expected_pred=scores['clean_predictions'][ix]
                # A prefix subset can end halfway through a historical GPU batch.
                # Recreate that exact batch for the equality audit, and separately
                # record deployment-context drift; never widen the parity tolerance.
                historical_batch=int(cache_info['binding']['batch_size'])
                if len(ix)<historical_batch:
                    extended=list(range(ix[0],min(ix[0]+historical_batch,len(cache['indices']))))
                    historical_clean=cache['clean_images'][extended].to(experiment.device)
                    historical_value=detector.score(historical_clean).cpu().numpy()[:len(ix)]
                    max_batch_context_drift=max(max_batch_context_drift,float(np.abs(value-historical_value).max()))
                    value=historical_value
                    logits=experiment.model(historical_clean)[:len(ix)]
                else:extended=ix
                adv=cache['adv_images'][extended].to(experiment.device)
                av=detector.score(adv).cpu().numpy()[:len(ix)]
                np.testing.assert_allclose(av,scores['adv_scores'][ix],rtol=1e-4,atol=1e-6)
                np.testing.assert_array_equal(experiment.model(adv).argmax(1).cpu().numpy()[:len(ix)],scores['adv_predictions'][ix])
                errors.append(float(np.abs(av-scores['adv_scores'][ix]).max()))
            np.testing.assert_allclose(value,expected_values,rtol=1e-4,atol=1e-6)
            np.testing.assert_array_equal(logits.argmax(1).cpu().numpy(),expected_pred)
            errors.append(float(np.abs(value-expected_values).max()));tested+=len(ids)
            if tested%512==0:print(f'LR forward parity {split}: {tested}',flush=True)
        reports[split]={'clean_images':tested,'standard_pgd_images':tested if split=='test' else 0,'max_abs_score_difference':max(errors)}
    audit={'verified':True,'scope':'identified_legacy_checkpoint_empirical_forward_parity_on_development_and_calibration',
        'historical_evaluation':str(source),'checkpoint_sha256':digest,'current_binding':current,'legacy_binding':legacy,
        'changed_code_keys':sorted(mismatches),'source_hashes':sources,'checks':reports,
        'max_clean_score_batch_context_drift':max_batch_context_drift,
        'tolerance':{'rtol':1e-4,'atol':1e-6},'global_checkpoint_loader_changed':False,
        'limitation':'Numerical parity on these images is not a proof for every input; final evaluation requires extension.'}
    save_json(audit_path,audit)
    print('Verified legacy LR forward parity',reports,flush=True)
    return detector
