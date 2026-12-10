"""Generate IG weight-development attacks on validation images, without test scoring."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluate_six_attacks import ScoreCapture, frozen_detector
from mechanism_audit import qp
from advdetect.attacks import build_attack
from advdetect.datasets.mstar import validate_classifier_dataset
from advdetect.models.mstar import MstarClassifier
from advdetect.utils.artifacts import create_run, finish_run, save_json, seed_everything, sha256_file
from advdetect.utils.config import load_config, resolve_path
from scripts.studies.sar_benchmark.generate_standard_attacks import read_data
from ig_fusion_diagnosis import read_json

DEFAULT = 'configs/experiments/studies/aspect_reference/mstar_csrd_auto_ig.yaml'


def prepare_model(name, config, output):
    settings = config['auto_ig']
    source = resolve_path(settings['source_run'])
    frozen = load_config(source/'config.yaml')
    prior = resolve_path(frozen['baseline_runs'][name])
    baseline = load_config(prior/'config.yaml')
    split = read_json(prior/'split_manifest.json')
    root = resolve_path(frozen['dataset_root'])
    conversion = read_json(root/'conversion_manifest.json')
    records = {r['output']:r for r in conversion['records']}
    checkpoint = resolve_path(frozen['checkpoint_dir'])/Path(baseline['checkpoints'][name]).name
    audit = read_json(source/f'{name}_audit.json')['inputs']
    assert sha256_file(checkpoint) == audit['checkpoint_sha256']
    assert sha256_file(root/'conversion_manifest.json') == audit['dataset_sha256']
    _, classes, val, labels, val_rows = read_data(dict(dataset_root=str(root),split='val'))
    indices = np.array([r['id'] for r in split['calibration']])
    assert [val_rows[i] for i in indices] == split['calibration']
    images, truth = val[indices], labels[indices].numpy()
    development = [dict(**r,scene=records[r['path']]['parent_scene']) for r in split['calibration']]
    dev_scenes = {r['scene'] for r in development}
    test_scenes = {records[r['path']]['parent_scene'] for r in split['test']}
    train_scenes = {records[r['path']]['parent_scene'] for r in split['train']}
    assert not dev_scenes & test_scenes
    if (output/'development_identities.json').exists():
        assert read_json(output/'development_identities.json')['samples']==development
    else:
        save_json(output/'development_identities.json',dict(split='val',samples=development,
            training_scene_overlap=len(train_scenes&dev_scenes), test_scene_overlap=0,
            normal_train_count=len(split['train']), normal_reference_fit_split='train'))
    device = torch.device(settings['device'])
    payload = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    validate_classifier_dataset(payload,root)
    classifier = MstarClassifier(payload).to(device,memory_format=torch.channels_last).eval().requires_grad_(False)
    assert classifier.classes == classes
    feature_run = resolve_path(frozen['spaced_blocks']['feature_run'])
    spatial_run = resolve_path(frozen['spaced_blocks']['three_block_run'])
    locked_run = resolve_path(frozen['mechanism']['frozen_run'])
    layers = read_json(locked_run/f'{name}_choices.json')['picks']['cka_mid']
    info = load_config(spatial_run/'config.yaml')['information']
    with np.load(feature_run/f'{name}_features.npz',allow_pickle=False) as pooled, np.load(
            spatial_run/f'{name}_features.npz',allow_pickle=False) as grids:
        encode, _, _ = frozen_detector(frozen,info,layers,pooled,grids)
        references = encode([pooled[f'train__{l}'] for l in layers],grids[f'train__grid__{layers[0]}'])[pooled['refs']]
        normal = encode([pooled[f'cal17__{l}'] for l in layers],grids[f'calibration__grid__{layers[0]}'])
    capturer = ScoreCapture(classifier,layers,layers[:1],info,device)
    def score(points,pred):
        shared = qp(references,points,pred,frozen)[0]
        independent = np.mean([qp(references[:,:,32*l:32*(l+1)],points[:,32*l:32*(l+1)],pred,frozen)[0]
                               for l in range(3)],axis=0)
        assert (shared-independent).min() > -2*frozen['detector']['gap_limit']
        return dict(csrd=shared,I=independent,G=np.maximum(shared-independent,0))
    with np.load(source/f'{name}_scores.npz',allow_pickle=False) as archived:
        normal_pred = archived['cal17_pred']
        scores = score(normal,normal_pred)
        for key,old in [('csrd','shared'),('I','independent'),('G','constraint_gap')]:
            np.testing.assert_allclose(scores[key],archived[f'{old}_cal17'],rtol=0,atol=1e-9)
    fresh, fresh_pred = capturer.collect(images,settings['feature_batch_size'],False)
    np.testing.assert_array_equal(fresh_pred,normal_pred)
    replay = encode([fresh[f'gap__{l}'] for l in layers],fresh[f'grid__{layers[0]}'])
    np.testing.assert_allclose(replay,normal,rtol=0,atol=5e-4)
    stored = dict(labels=truth,scenes=np.array([r['scene'] for r in development]),normal_pred=normal_pred,
                  **{f'{k}_normal':v for k,v in scores.items()})
    logs = []
    for case,budget in [('pgd_4_255',4),('pgd_8_255',8)]:
        start = perf_counter()
        attack_options = dict(name='pgd',norm='Linf',epsilon=budget/255,step_size=budget/1020,
                              steps=settings['attack_steps'],random_start=True)
        attacker = build_attack(classifier,attack_options)
        seed_everything(settings['attack_seed']+settings['models'].index(name)*100+budget)
        changed=[]
        for offset in range(0,len(images),settings['attack_batch_size']):
            part=images[offset:offset+settings['attack_batch_size']].to(device,memory_format=torch.channels_last)
            target=torch.from_numpy(truth[offset:offset+len(part)]).to(device)
            altered=attacker(part,target).detach().cpu()
            assert torch.isfinite(altered).all() and altered.min()>=0 and altered.max()<=1
            assert (altered-images[offset:offset+len(part)]).abs().max() <= budget/255+1e-6
            changed.append(altered)
        changed=torch.cat(changed)
        np.save(output/f'{name}_{case}_validation_adv.npy',changed.numpy())
        features,pred=capturer.collect(changed,settings['feature_batch_size'],False)
        points=encode([features[f'gap__{l}'] for l in layers],features[f'grid__{layers[0]}'])
        values=score(points,pred)
        stored.update({f'{k}_{case}':v for k,v in values.items()})
        stored[f'{case}_pred']=pred
        stored[f'{case}_success']=(normal_pred==truth)&(pred!=truth)
        logs.append(dict(condition=case,attack=attack_options,success=int(stored[f'{case}_success'].sum()),
                         normal_correct=int((normal_pred==truth).sum()),seconds=perf_counter()-start))
        print(f'{name} {case}: {logs[-1]}',flush=True)
    np.savez_compressed(output/f'{name}_development.npz',**stored)
    save_json(output/f'{name}_development.json',dict(checkpoint_sha256=sha256_file(checkpoint),
        dataset_sha256=sha256_file(root/'conversion_manifest.json'),source_split_sha256=sha256_file(prior/'split_manifest.json'),
        source_score_sha256=sha256_file(source/f'{name}_scores.npz'),layers=layers,conditions=logs,
        development_split='val',pixel_count=len(images),test_images_used_for_weight_fit=0,
        training_scene_overlap=len(train_scenes&dev_scenes),validation_test_scene_overlap=0))
    del classifier,payload,capturer
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=DEFAULT)
    args=parser.parse_args()
    config=load_config(args.config)
    settings=config['auto_ig']
    output=create_run(config,'mstar-csrd-auto-ig')
    print(f'RUN_DIR={output}',flush=True)
    torch.set_num_threads(settings['cpu_threads'])
    try:
        with threadpool_limits(limits=settings['cpu_threads']):
            for name in settings['models']:
                prepare_model(name,config,output)
    except BaseException as error:
        finish_run(output,'failed',error=str(error))
        raise
    finish_run(output,'development_ready',test_scores_used_for_weight_fitting=False)


if __name__=='__main__':main()
