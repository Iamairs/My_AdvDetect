"""Run the authorized full benchmark sequentially, resuming completed stages."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import numpy as np
from advdetect.utils.artifacts import create_run, finish_run, save_json
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.reporting import export_csv, write_table


def aggregate(directory, children):
    grouped={}
    for child in children:
        root=resolve_path(child['directory'])
        for category in ('standard','adaptive','ablation','natural_change','cost'):
            path=root/f'{category}_metrics.json'
            if not path.is_file():
                continue
            for row in json.loads(path.read_text(encoding='utf-8')):
                keys=(category,row.get('method'),row.get('attack',row.get('change')),row.get('calibration'))
                grouped.setdefault(keys,[]).append(row)
    result=[]
    for key,values in grouped.items():
        output=dict(zip(('category','method','attack_or_change','calibration'),key))
        output['seeds_completed']=len(values)
        for field in ('auroc_all','auroc_clean_correct_vs_successful','tpr_successful','clean_fpr_all',
                      'tpr_at_empirical_fpr5_successful','joint_bypass_clean_correct','fpr_all_normal','median_ms','extra_persistent_tensor_bytes'):
            numbers=[r[field] for r in values if r.get(field) is not None]
            if numbers:
                output[field+'_mean']=float(np.mean(numbers))
                output[field+'_std']=float(np.std(numbers,ddof=1)) if len(numbers)>1 else None
        result.append(output)
    save_json(directory/'aggregate.json',result)
    export_csv(directory/'aggregate.csv',result)
    def display(row,field,percentage=False):
        mean,sd=row.get(field+'_mean'),row.get(field+'_std')
        if mean is None:
            return '—'
        scale=100 if percentage else 1
        return f'{mean*scale:.3f}' + (f' ± {sd*scale:.3f}' if sd is not None else '') + ('%' if percentage else '')
    lines=['# SAR统一实验：多随机种子汇总','',
           '**范围：**MSTAR/ResNet18既有数据的完整规模探索适配；标准攻击1939张，自适应为预先冻结的分层256张。目标源过去参与过研究，不能称为新独立盲测。',
           '', '三次使用同一分类器检查点和固定数据划分，重复检测拟合、搜索与攻击随机性；不代表三次独立分类器训练或新数据采集。',
           '',f'已完成种子：{[c["seed"] for c in children if c["status"]=="complete"]}；下面的±是不同种子间的样本标准差，不是置信区间。','',
           '## 标准攻击（15°独立正常校准）','']
    rows=[r for r in result if r['category']=='standard' and r['calibration']=='target_calibration']
    lines.append(write_table(['方法','攻击','种子数','AUROC全部','AUROC成功口径','固定阈值TPR（成功）','评价集FPR'],
                            [[r['method'],r['attack_or_change'],r['seeds_completed'],display(r,'auroc_all'),display(r,'auroc_clean_correct_vs_successful'),
                              display(r,'tpr_successful',True),display(r,'clean_fpr_all',True)] for r in rows]))
    transfer = {
        (r['method'], r['calibration']): r for r in result
        if r['category']=='standard' and r['attack_or_change']=='autoattack_8px'
    }
    names=list(dict.fromkeys(row['method'] for row in rows))
    lines += ['', '## 阈值跨俯仰角迁移', '',
              '同一15°正常评价集上的FPR；目标域重新校准条件需具备486张15°正常图，不能视为源域阈值直接泛化。', '']
    lines.append(write_table(['方法','17°阈值直接迁移FPR','15°正常校准后FPR'],
                            [[name,display(transfer[(name,'source_calibration')],'clean_fpr_all',True),
                              display(transfer[(name,'target_calibration')],'clean_fpr_all',True)] for name in names]))
    lines += ['','## 自适应攻击','']
    rows=[r for r in result if r['category']=='adaptive' and r['calibration']=='target_calibration']
    lines.append(write_table(['方法','种子数','联合绕过率','AUROC全部','成功攻击检出率'],
                            [[r['method'],r['seeds_completed'],display(r,'joint_bypass_clean_correct',True),display(r,'auroc_all'),display(r,'tpr_successful',True)] for r in rows]))
    lines += ['','## 分种子产物','']
    lines += [f'- 种子{c["seed"]}：[{c["status"]}]({Path(c["directory"]).as_posix()}/研究结果.md)' for c in children]
    (directory/'多种子结果汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/experiments/studies/sar_benchmark/mstar_resnet18.yaml')
    parser.add_argument('--run-dir')
    args=parser.parse_args()
    config=load_config(args.config)
    directory=resolve_path(args.run_dir) if args.run_dir else create_run(config,'sar-repeated-comparison')
    manifest_path=directory/'children.json'
    children=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else []
    print('REPEATS_DIRECTORY='+str(directory),flush=True)
    for seed in config['evaluation']['seeds']:
        previous=next((c for c in children if c['seed']==seed),None)
        if previous is not None and previous['status']=='complete':
            continue
        if previous is None:
            child_config={**config,'seed':int(seed)}
            child_directory=create_run(child_config,'mstar-unified-full')
            previous={'seed':seed,'directory':str(child_directory),'status':'running'}
            children.append(previous)
        else:
            child_directory=resolve_path(previous['directory'])
        save_json(manifest_path,children)
        print(f'START seed={seed} directory={child_directory}',flush=True)
        with (child_directory/'console.log').open('a',encoding='utf-8',buffering=1) as stream:
            command=[sys.executable,str(ROOT/'scripts/studies/sar_benchmark/run_benchmark.py'),
                     '--config',str(child_directory/'config.yaml'),'--run-dir',str(child_directory),'--stage','all']
            status=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).returncode
        previous['status']='complete' if status==0 else 'failed'
        previous['exit_code']=status
        save_json(manifest_path,children)
        aggregate(directory,children)
        print(f'FINISH seed={seed} status={previous["status"]}',flush=True)
        if status:
            finish_run(directory,'failed',failed_seed=seed)
            raise SystemExit(status)
    finish_run(directory,'complete')
    print('SUMMARY='+str(directory/'多种子结果汇总.md'),flush=True)


if __name__=='__main__':
    main()
