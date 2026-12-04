"""Measure the held-out cost of calibrating for benign changes."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import Subset
import yaml

from run import CASES, MODELS, ROOT, CertifiedSimplexQP, Spec, Study, clean_batches, extract, read, table, transformed_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    out = parser.parse_args().run.resolve()
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    snapshot = ROOT/cfg['source_snapshot']
    sys.path[:0] = [str(snapshot),str(snapshot/'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.evaluation.metrics import calibrate_threshold
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import sha256_file
    from research.r002_shared_reference.detector import choose_medoids,fit_transform,transform
    from research.r015_sar_benchmark.comparison import FeatureView

    base, cache, models = (ROOT/cfg[k] for k in ('dataset','cache','weights'))
    split, checks = [read(out/f'{name}.json') for name in ('split','verification')]
    cal, ev = [np.asarray(split[k]) for k in ('calibration','evaluation')]
    features = yaml.safe_load((snapshot/'configs/experiments/studies/sar_benchmark/'
                               'mstar_v3_detector_comparison.yaml').read_text(encoding='utf-8'))['features']
    data = {s:MstarImages(base/s) for s in ('train','test')}
    calibration_set = Subset(data['test'],cal.tolist())
    device = torch.device(cfg['device'])
    torch.set_num_threads(4)
    rows, numerical = [], []
    for model in MODELS:
        checkpoint = models/Path(read(cache/model/CASES[0]/'manifest.json')['checkpoint']).name
        if sha256_file(checkpoint)!=checks[model]['checkpoint_sha256']:
            raise ValueError(f'Checkpoint mismatch: {model}')
        payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
        validate_classifier_dataset(payload,base)
        view = FeatureView(MstarClassifier(payload).to(device).eval(),features[model])
        _, train = extract(view,clean_batches(data['train'],cfg['batch_size']),device)
        with threadpool_limits(limits=2):
            transforms = [fit_transform(x,cfg['wide_pca_dim']) for x in train]

        def embed(values):
            return [transform(x,t).numpy() for x,t in zip(values,transforms,strict=True)]

        def measure(batches):
            pred, values = extract(view,batches,device)
            return pred,embed(values)

        controls = {'clean_15':measure(clean_batches(calibration_set,cfg['batch_size']))}
        for source, strengths in (
            ('brightness',cfg['brightness_factors']),('contrast',cfg['contrast_factors']),
            ('translation',cfg['translation_pixels']),
        ):
            for strength in strengths:
                controls[f'{source}_{strength:g}'] = measure(transformed_batches(calibration_set,cfg,source,strength))
        keys = ('layers','dims','weights','refs','bank','seed')
        with np.load(out/f'{model}.npz',allow_pickle=False) as file, threadpool_limits(limits=2):
            study = Study(embed(train),np.asarray(data['train'].targets),None,None,cfg,choose_medoids,CertifiedSimplexQP)
            truth, pred = file['labels'],file['predictions']
            if not np.array_equal(controls['clean_15'][0],pred[0,cal]):
                raise ValueError(f'Calibration prediction mismatch: {model}')
            success = (pred[0,ev]==truth[ev]) & (pred[1:,ev]!=truth[ev])
            saved = {}
            for role in ('original','tuned','single96'):
                spec_data = checks[model]['locked'][role]
                spec = Spec(*(tuple(spec_data[k]) if isinstance(spec_data[k],list) else spec_data[k] for k in keys))
                calibration = {case:study.score(spec,values,predicted) for case,(predicted,values) in controls.items()}
                score = file[f'{role}__score']
                difference = float(np.max(np.abs(score[0,:len(cal)]-calibration['clean_15'])))
                if not np.allclose(score[0,:len(cal)],calibration['clean_15'],atol=2e-5,rtol=2e-5):
                    raise ValueError(f'Calibration scores did not reproduce: {model}/{role}: {difference}')
                calibration['clean_15'] = score[0,:len(cal)]
                saved.update({f'{role}__{case}':x for case,x in calibration.items()})

                def threshold(values):
                    return calibrate_threshold(values,cfg['target_fpr'])['threshold']

                limits = dict(clean_only=threshold(calibration['clean_15']),
                              balanced_pool=threshold(np.concatenate(list(calibration.values()))),
                              group_max=max(threshold(x) for x in calibration.values()))
                for mode, cut in limits.items():
                    for case in calibration:
                        values = file[f'{role}__{case}'] if case!='clean_15' else score[0,len(cal):]
                        rows.append(dict(model=model,role=role,mode=mode,threshold=cut,cohort='normal',
                                         condition=case,n=len(values),flagged=int(np.count_nonzero(values>cut))))
                    for i, case in enumerate(CASES,1):
                        values = score[i,len(cal):][success[i-1]]
                        rows.append(dict(model=model,role=role,mode=mode,threshold=cut,cohort='cached_misclassified',
                                         condition=case,n=len(values),flagged=int(np.count_nonzero(values>cut))))
                numerical.append(dict(model=model,role=role,max_gap=max(study.max_gap.values()),
                                      clean_score_max_difference=difference))
            np.savez_compressed(out/f'{model}_control_calibration.npz',**saved)
        del view
        print(f'{model}: adjusted calibration evaluated',flush=True)
    table(out/'calibration_probe.csv',rows)
    table(out/'calibration_probe_audit.csv',numerical)
    lines = ['# 正常成像变化的阈值复核','',
             '观察到评价图的亮度和对比度变化引发高误报后，补充检验阈值本身能否处理此问题。'
             '在 243 张场景互斥的校准图上制作同样的六种正常变化，保持特征、参考库和分数固定。'
             '比较仅原图校准、七种条件等量合并校准，以及各条件独立校准后取最高报警线。', '',
             '| 模型 | 配置 | 阈值校准方法 | 原图误报率 | 六种变化最高误报率 | 四种缓存平均检出率 |',
             '|---|---|---|---:|---:|---:|']
    for model in MODELS:
        for role in ('original','tuned','single96'):
            for mode in ('clean_only','balanced_pool','group_max'):
                cells = [r for r in rows if (r['model'],r['role'],r['mode'])==(model,role,mode)]
                clean = next(x for x in cells if x['condition']=='clean_15')
                normal = max(x['flagged']/x['n'] for x in cells if x['cohort']=='normal' and x['condition']!='clean_15')
                hit = np.mean([x['flagged']/x['n'] for x in cells if x['cohort']=='cached_misclassified'])
                lines.append(f"| {model} | {role} | {mode} | {clean['flagged']/clean['n']:.1%} | {normal:.1%} | {hit:.1%} |")
    lines += ['', '[各条件明细](calibration_probe.csv) · [校准分数重放及求解核验](calibration_probe_audit.csv)']
    (out/'calibration_probe.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
