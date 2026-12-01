"""Fit project baselines and score the frozen SMGAA3 cache."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.detectors.baselines.sar import LIDDetector, MahalanobisDetector, linear_score
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import choose_device, create_run, finish_run, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r018_aspect_reference.cache_followup import load_validation_cache
from research.r018_aspect_reference.matched_count import read_rows
from research.r018_aspect_reference.reporting import auc, nrate, ratio_text, roc_threshold
from research.r018_aspect_reference.study import features, load_cache_groups, load_json, write_csv


@torch.inference_mode()
def predict(detector, batches, device, vector=False):
    predictions, scores = [], []
    for batch in batches:
        images = batch if isinstance(batch, torch.Tensor) else batch[0]
        logits, score = detector.vector(images.to(device)) if vector else detector(images.to(device))
        predictions.append(logits.argmax(1).cpu())
        scores.append(score.cpu())
    return torch.cat(predictions).numpy(), torch.cat(scores)


def compare(cfg, out):
    fit_run, matched_run, two_stage_run = map(resolve_path, (cfg['fit_run'], cfg['matched_run'], cfg['two_stage_run']))
    inputs = load_config(fit_run/'config.yaml')
    binding = load_json(fit_run/'input_binding.json')
    split = load_json(fit_run/'split_manifest.json')
    if split != load_json(matched_run/'split_manifest.json'):
        raise ValueError('Evaluation partitions differ')
    dataset_root, checkpoint = map(resolve_path, (inputs['dataset_root'], inputs['checkpoint']))
    manifest_path = dataset_root/'conversion_manifest.json'
    if sha256_file(checkpoint) != binding['weight_sha256'] or sha256_file(manifest_path) != binding['conversion_manifest_sha256']:
        raise ValueError('Input data or model differs')
    manifest = {r['output']:r for r in load_json(manifest_path)['records']}
    device = choose_device(binding['device'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    validate_classifier_dataset(payload, dataset_root)
    model = MstarResNet18(payload).to(device).eval()
    datasets = {key:MstarImages(dataset_root/key) for key in ('train','val','test')}
    for part in ('train','test'):
        for path, _ in datasets[part].dataset.samples:
            file = Path(path)
            if sha256_file(file) != manifest[file.relative_to(dataset_root).as_posix()]['png_sha256']:
                raise ValueError('Changed PNG')
    test_meta = [manifest[Path(p).relative_to(dataset_root).as_posix()] for p,_ in datasets['test'].dataset.samples]
    case_def = {**inputs['caches'][0], 'perturbations':['SMGAA3'], 'normal_controls':[]}
    groups, hashes, ids = load_cache_groups({'caches':[case_def]}, test_meta, datasets['test'],
                                          binding['weight_sha256'], binding['conversion_manifest_sha256'])
    if ids != split['cache_ids'] or any(binding['cache_files'][root][name] != h for root, files in hashes.items() for name,h in files.items()):
        raise ValueError('Evaluation cache differs from the CSRD cache')

    bs = inputs['batch_size']
    train_loader = DataLoader(datasets['train'], batch_size=bs)
    normal_loader = DataLoader(datasets['test'], batch_size=bs)
    attack_batches = groups['SMGAA3']['images'].split(bs)
    train_y = torch.tensor(datasets['train'].targets)
    pooled, _ = features(model, train_loader, {'stages':[1,2,3,4]}, device)
    md = MahalanobisDetector(model, **cfg['md'])
    md.fit_features([pooled[i-1] for i in md.stages], train_y, len(model.classes))
    md.scales = predict(md, train_loader, device, vector=True)[1].mean(0).clamp_min(1e-6)
    lid_options = cfg['lid']
    lid = LIDDetector(model, stages=lid_options['stages'], neighbors=lid_options['neighbors'])
    rng = np.random.default_rng(inputs['seed'])
    chosen = rng.permutation(len(train_y))[:lid_options['reference_count']]
    lid.references = [pooled[s-1][chosen].to(device) for s in lid.stages]
    validation = read_rows(matched_run/'val_clean_scores.csv')
    cache = resolve_path(cfg['lid_fit_cache'])
    methods = {'MD':(predict(md,normal_loader,device),predict(md,attack_batches,device))}
    lid_inputs = {}
    normal_vector = predict(lid, normal_loader, device, vector=True)[1]
    attack_vector = predict(lid, attack_batches, device, vector=True)[1]
    for case in lid_options['fit_cases']:
        val_ids, val_changed, val_hashes = load_validation_cache(cache,case,datasets['val'],validation,binding)
        val_scenes = {validation[i]['scene'] for i in val_ids}
        if val_scenes.intersection(r['parent_scene'] for r in test_meta):
            raise ValueError('LID fitting scenes overlap 15-degree data')
        clean = torch.stack([datasets['val'][i][0] for i in val_ids])
        gen = torch.Generator().manual_seed(inputs['seed'])
        noisy = (clean+torch.randn(clean.shape,generator=gen)*lid_options['noise_std']).clamp(0,1)
        all_images = torch.cat([clean,noisy,val_changed['images']])
        train_vector = predict(lid,all_images.split(bs),device,vector=True)[1]
        lid.fit_linear(train_vector.numpy(),np.r_[np.zeros(len(clean)*2),np.ones(len(clean))],inputs['seed'])
        # Check that reusing vectors reproduces the detector's regular forward path.
        normal_pred, normal_score = predict(lid,normal_loader,device)
        attack_pred, attack_score = predict(lid,attack_batches,device)
        for vector, score in ((normal_vector, normal_score), (attack_vector, attack_score)):
            projected = linear_score(vector,lid.mean,lid.std,lid.weight,lid.bias)
            torch.testing.assert_close(projected,score,atol=2e-6,rtol=2e-6)
        methods[f'LID_{case}'] = ((normal_pred,normal_score),(attack_pred,attack_score))
        lid_inputs[case] = {'originals':len(clean),'scenes':len(val_scenes),'hashes':val_hashes}

    normal = read_rows(two_stage_run/'test_clean_scores.csv')
    disturbed = read_rows(two_stage_run/'SMGAA3_scores.csv')
    old_clean = read_rows(matched_run/'test_clean_scores.csv')
    old_adv = read_rows(matched_run/'SMGAA3_scores.csv')
    if [r['test_id'] for r in disturbed] != list(map(str,ids)):
        raise ValueError('Cache order differs')
    normal_pred = np.array([int(row['pred']) for row in normal])
    attack_pred = np.array([int(row['pred']) for row in disturbed])
    for (p,_),(q,_) in methods.values():
        if not np.array_equal(normal_pred,p) or not np.array_equal(attack_pred,q):
            raise ValueError('Classifier predictions differ from CSRD')
    for tag, left, right, field in [('CSRD_64',old_clean,old_adv,'A_global64'),
                                    ('CSRD_feature32',normal,disturbed,'feature32')]:
        methods[tag] = ((normal_pred,[float(r[field]) for r in left]),(attack_pred,[float(r[field]) for r in right]))
    labels = np.array([int(r['label']) for r in disturbed])
    success = (normal_pred[ids]==labels)&(attack_pred!=labels)
    assert len(ids)==100 and int(success.sum())==61
    stats, scored = {},{}
    for tag, ((_,ns),(_,ats)) in methods.items():
        n,a = [np.asarray(value.numpy() if isinstance(value,torch.Tensor) else value,dtype=float) for value in (ns,ats)]
        expected_fpr = inputs['target_fpr']
        cal, ev = n[split['test']['calibration']],n[split['test']['evaluation']]
        tau = calibrate_threshold(cal,expected_fpr)['threshold']
        cutoff = roc_threshold(ev,expected_fpr)
        stats[tag] = {'threshold':tau,'matched_cutoff':cutoff,'normal_fpr':nrate(ev>tau),
                      'matched_fpr':nrate(ev>cutoff),'frozen_detection':nrate(a[success]>tau),
                      'matched_detection':nrate(a[success]>cutoff),
                      'auroc_61':auc(ev,a[success]),'auroc_100':auc(ev,a)}
        scored[tag] = (n,a)
    for name, index, rows in [('normal',0,normal),('SMGAA3',1,disturbed)]:
        write_csv(out/f'{name}_scores.csv',[{**{k:r[k] for k in ('test_id','label','pred')},
            **{tag:float(v[index][i]) for tag,v in scored.items()}} for i,r in enumerate(rows)])
    save_json(out/'summary.json',{'results':stats,'lid_fit':lid_inputs,'lid_reference_ids':chosen.tolist(),
              'cache_audit':hashes,'normal_calibration':len(split['test']['calibration']),
              'normal_evaluation':len(split['test']['evaluation']),'success':int(success.sum())})
    lines = ['# MSTAR v3 上的 SMGAA3 检测对比','','511 张正常图校准，1914 张正常图测误报，原有 100 张扰动图中 61 张由判对变为判错。',
             'LID 两种拟合设置均使用同一批 10 张 17° 原图及其普通噪声版本，正类分别采用已有 PGD8 和 SMGAA3 缓存。MD 用 2334 张训练图拟合。',
             '', '| 方法 | AUROC，61 张 | AUROC，100 张 | 实际误报 | 冻结阈值检出 | 同约 5% 误报检出 |',
             '|---|---:|---:|---:|---:|---:|']
    for tag,item in stats.items():
        lines.append(f"| {tag} | {item['auroc_61']:.4f} | {item['auroc_100']:.4f} | {ratio_text(item['normal_fpr'])} | {ratio_text(item['frozen_detection'])} | {ratio_text(item['matched_detection'])} |")
    lines.extend(['','AUROC 使用全部 1914 张正常评价图作为负类。约 5% 误报列取评价 ROC 的工作点。LID 的拟合样本量较小，同协议的样本和评分保存在运行目录。',''])
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/aspect_reference/mstar_v3_lid_md_smgaa3.yaml')
    settings = load_config(parser.parse_args().config)
    directory = create_run(settings,'mstar-lid-md-smgaa3')
    print(f'RUN_DIR={directory}',flush=True)
    try:
        torch.set_num_threads(4)
        with threadpool_limits(limits=4):
            compare(settings,directory)
    except Exception as exc:
        finish_run(directory,'failed',error=str(exc))
        raise
    finish_run(directory,'complete')
