"""Three conditional repeats: fixed primary/anchor, seeded reference fits/attacks."""
from __future__ import annotations
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from advdetect.utils.artifacts import create_run,finish_run,save_json
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.reporting import write_table,export_csv


def aggregate(directory,children):
    grouped={}
    for child in children:
        if child['status']!='complete':
            continue
        root=resolve_path(child['directory'])
        for category in ['standard','adaptive','natural_change','cost']:
            rows=json.loads((root/f'{category}_metrics.json').read_text(encoding='utf-8'))
            for row in rows:
                key=(category,row['method'],row.get('attack',row.get('change')),row.get('calibration'))
                grouped.setdefault(key,[]).append(row)
    result=[]
    fields=['auroc_all','auroc_clean_correct_vs_successful','tpr_successful','clean_fpr_all',
            'tpr_at_empirical_fpr5_successful','joint_bypass_clean_correct','fpr_all_normal',
            'median_ms','extra_persistent_tensor_bytes','classification_accuracy']
    for key,values in grouped.items():
        output=dict(zip(['category','method','attack_or_change','calibration'],key));output['seeds_completed']=len(values)
        for field in fields:
            numbers=[r[field] for r in values if r.get(field) is not None]
            if numbers:
                output[field+'_mean']=float(np.mean(numbers))
                output[field+'_std']=float(np.std(numbers,ddof=1)) if len(numbers)>1 else None
        result.append(output)
    save_json(directory/'aggregate.json',result);export_csv(directory/'aggregate.csv',result)
    from scripts.studies.sar_benchmark.build_summary import mean_sd
    lines=['# CSRD_QF三种子条件重复','',
           '主分类器与鲁棒参照编码器固定，参照编码器只训练一次；使用三个已有CSRD参考拟合种子并重复攻击随机性。不是三次独立对抗训练。沿用1939张评价图与256张固定自适应子集。',
           '', '现有486张15°正常图细分为243张映射拟合与243张阈值校准，各种子保持同一角色身份。所有对照统一使用243张设阈值。±是种子间样本标准差。',
           '', '## 标准攻击','']
    rows=[r for r in result if r['category']=='standard' and r['calibration']=='target_calibration']
    lines.append(write_table(['方法','攻击','种子数','AUROC全部','AUROC成功口径','TPR@FPR≤5%成功','固定阈值成功TPR','正常FPR'],
                 [[r['method'],r['attack_or_change'],r['seeds_completed'],mean_sd(r,'auroc_all'),mean_sd(r,'auroc_clean_correct_vs_successful'),
                   mean_sd(r,'tpr_at_empirical_fpr5_successful',True),mean_sd(r,'tpr_successful',True),mean_sd(r,'clean_fpr_all',True)] for r in rows]))
    lines += ['', '## 完整流程自适应攻击','']
    rows=[r for r in result if r['category']=='adaptive' and r['calibration']=='target_calibration']
    lines.append(write_table(['方法','种子数','联合绕过率','AUROC全部','成功攻击检出率'],
                 [[r['method'],r['seeds_completed'],mean_sd(r,'joint_bypass_clean_correct',True),mean_sd(r,'auroc_all'),mean_sd(r,'tpr_successful',True)] for r in rows]))
    lines += ['', '## 成本','']
    rows=[r for r in result if r['category']=='cost']
    lines.append(write_table(['方法','每图中位耗时 / ms','额外常驻张量 / MiB'],
                 [[r['method'],mean_sd(r,'median_ms'),f'{r["extra_persistent_tensor_bytes_mean"]/2**20:.3f}'] for r in rows]))
    lines += ['', '## 每次运行','']
    lines += [f'- 种子{c["seed"]}，{c["status"]}：[结果]({Path(c["directory"]).as_posix()}/研究结果.md)' for c in children]
    (directory/'融合三种子汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--baseline-suite',required=True)
    parser.add_argument('--first-run',required=True);parser.add_argument('--run-dir')
    args=parser.parse_args();first=resolve_path(args.first_run);config=load_config(first/'config.yaml')
    directory=resolve_path(args.run_dir) if args.run_dir else create_run(config,'sar-fusion-repeats')
    baselines=json.loads((resolve_path(args.baseline_suite)/'children.json').read_text(encoding='utf-8'))
    path=directory/'children.json'
    children=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else [{'seed':config['seed'],'directory':str(first),'status':'running'}]
    save_json(path,children)
    env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
    print('FUSION_REPEATS_DIRECTORY='+str(directory),flush=True)
    try:
        for baseline in baselines:
            seed=baseline['seed'];child=next((c for c in children if c['seed']==seed),None)
            if child is None:
                cfg=copy.deepcopy(config);cfg['seed']=seed
                cfg['fusion']['baseline_run']=resolve_path(baseline['directory']).relative_to(ROOT).as_posix()
                root=create_run(cfg,'mstar-quantile-fusion-full')
                child={'seed':seed,'directory':str(root),'status':'running'};children.append(child);save_json(path,children)
                print(f'START seed={seed} directory={root}',flush=True)
                with (root/'console.log').open('w',encoding='utf-8',buffering=1) as log:
                    status=subprocess.run([sys.executable,str(ROOT/'scripts/studies/sar_benchmark/run_fusion.py'),
                         '--config',str(root/'config.yaml'),'--run-dir',str(root)],cwd=ROOT,env=env,
                         stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).returncode
                if status:
                    raise RuntimeError(f'Fusion seed {seed} failed')
            root=resolve_path(child['directory'])
            while True:
                state=json.loads((root/'metadata.json').read_text(encoding='utf-8'))['status']
                if state=='complete':
                    break
                if state=='failed':
                    raise RuntimeError(f'Fusion seed {seed} failed')
                time.sleep(10)
            if not (root/'replay_audit.json').is_file():
                command=[sys.executable,str(ROOT/'scripts/studies/sar_benchmark/verify_results.py'),'--run-dir',str(root)]
                result=subprocess.run(command,cwd=ROOT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if result.returncode:
                    raise RuntimeError(f'Fusion seed {seed} independent replay failed')
            child['status']='complete';save_json(path,children);aggregate(directory,children)
            print(f'FINISH seed={seed}',flush=True)
        roles=[json.loads((resolve_path(c['directory'])/'data_manifest.json').read_text(encoding='utf-8'))['ids'] for c in children]
        if any(r['normalization_fit']!=roles[0]['normalization_fit'] or r['target_calibration']!=roles[0]['target_calibration'] or r['evaluation']!=roles[0]['evaluation'] for r in roles):
            raise AssertionError('Fusion role identities changed between seeds')
        save_json(directory/'repeat_scope_audit.json',{'primary_classifier_fixed':True,'reference_encoder_fixed':True,
                  'reference_encoder_training_repeats':1,'reference_bank_and_attack_seeds':[c['seed'] for c in children],
                  'normalization_threshold_evaluation_ids_identical_between_repeats':True})
        finish_run(directory,'complete');print('FUSION_REPEATS_COMPLETE='+str(directory),flush=True)
    except BaseException as error:
        finish_run(directory,'failed',error=repr(error));raise


if __name__=='__main__':
    main()
