"""Recount the discovery experiment and display all singleton positions."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata,spearmanr
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/r018_aspect_reference'))
from layer_evidence import CASES,MODELS,read

MODEL = dict(zip(MODELS,('ResNet18','MobileNetV1','ViT-Tiny/16'),strict=True))
ROLES = ('auto','auto_single','coarse','coarse_fixed','uniform_depth','random_mean',
         'cache_dev','best_tested','best_single')


def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def write(path,data):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def rank_auc(a,b):
    n,m=len(a),len(b)
    return (rankdata(np.r_[a,b])[n:].sum()-m*(m+1)/2)/(n*m)


def verify(out,cfg,split,lock,discovery,metrics,normal,paired):
    def digest(path):
        return hashlib.sha256((out/path).read_bytes()).hexdigest()
    assert not lock['cache_opened'] and lock['score_hash']==digest('normal_search.csv')
    assert lock['discovery_hash']==digest('discovered.json')
    assert read(out/'audit.json')['lock_sha256']==digest('locked_before_cache.json')
    dev,cal,ev = [np.asarray(split[x]) for x in ('development','calibration','evaluation')]
    h=len(dev)+len(cal)
    lookup={(r['model'],r['key'],r['condition']):r for r in metrics}
    counts=dict(normal_arrays=0,evaluation_metrics=0,paired_comparisons=0)
    for model in MODELS:
        with np.load(out/f'{model}_normal_scores.npz',allow_pickle=False) as data:
            for row in [r for r in normal if r['model']==model]:
                arr=data[row['layers']]
                assert arr.shape==data['logits'].shape and np.isfinite(arr).all()
                counts['normal_arrays']+=1
            refs=data['refs']
            assert refs.shape==(data['logits'].shape[1],cfg['reference_count'])
            assert np.unique(refs).size==refs.size
            for width in cfg['candidate_widths']:
                keys={f"{width}/{x['id']}" for x in discovery[model]['retained'] if int(x['dims'])>=width}
                assert keys.issubset(lock['choices'][model][str(width)]['evaluation'])
        with np.load(out/f'{model}_evaluation.npz',allow_pickle=False) as data:
            y,pred=data['labels'][ev],data['prediction'][:,ev]
            groups=[set(data['scenes'][x]) for x in (dev,cal,ev)]
            assert len(set.union(*groups))==sum(map(len,groups))
            for r in [x for x in metrics if x['model']==model]:
                i=CASES.index(r['condition'])+1
                score=data[r['key']]
                a,b=score[0,h:],score[i,h:]
                hit=b[(pred[0]==y)&(pred[i]!=y)]
                assert len(hit)==int(r['n']) and np.isclose(rank_auc(a,hit),float(r['auroc']))
                assert np.isclose(rank_auc(a,b),float(r['auroc_all']))
                rate=cfg['target_fpr']
                match=np.sort(a)[-1-int(rate*len(a))]
                frozen=np.sort(score[0,len(dev):h])[int(np.ceil((len(cal)+1)*(1-rate)))-1]
                for typ,lim in (('matched',match),('frozen',frozen)):
                    assert np.count_nonzero(a>lim)==int(r[f'{typ}_fp'])
                    assert np.count_nonzero(hit>lim)==int(r[f'{typ}_hits'])
                counts['evaluation_metrics']+=1
            for r in [x for x in paired if x['model']==model]:
                case=r['condition']
                i=CASES.index(case)+1
                take=(pred[0]==y)&(pred[i]!=y)
                a,b=[data[r[k]][i,h:][take]>float(lookup[model,r[k],case]['matched_cut']) for k in ('auto','baseline')]
                assert (int((a&~b).sum()),int((b&~a).sum()))==(int(r['new_hits']),int(r['lost_hits']))
                counts['paired_comparisons']+=1
    assert list(counts.values())==[len(normal),len(metrics),len(paired)]
    (out/'independent_check.json').write_text(json.dumps(dict(status='passed',**counts),indent=2)+'\n',encoding='utf-8')
    return lookup,counts


def aggregate(out,cfg,lock,discovered,metrics,normal):
    ranked={(r['model'],r['layers']):float(r['proxy_tpr']) for r in normal}
    attack_dev=csv_rows(out/'cache_development.csv')
    dev_index={(r['model'],r['key'],r['condition']):float(r['tpr']) for r in attack_dev}
    all_rows,singles=[],[]
    for model in MODELS:
        points={x['id']:x['path'] for x in discovered[model]['retained']}
        def paths(k):
            return ' / '.join(points[x] for x in k.split('/')[1].split('+'))
        for width in cfg['candidate_widths']:
            lock_row=lock['choices'][model][str(width)]
            available=list(lock_row['evaluation'])
            singleton=[k for k,v in lock_row['evaluation'].items() if len(v)==1]
            def avg(k,metric='matched_hits'):
                rows=[metrics[model,k,c] for c in CASES]
                return float(np.mean([float(r[metric])/(int(r['n']) if metric.endswith('_hits') else 1) for r in rows]))
            for k in singleton:
                singles.append(dict(model=model,width=width,key=k,path=paths(k),
                                    historical=k.split('/')[1] in discovered[model]['historical_ids'],
                                    proxy_tpr=ranked[model,k],matched_tpr=avg(k),auroc=avg(k,'auroc')))
            for role in ROLES:
                if role=='random_mean':
                    chosen=[lock_row[f'random_{s}'] for s in cfg['random_baseline_seeds']]
                elif role=='cache_dev':
                    chosen=[min(available,key=lambda k:(-np.mean([dev_index[model,k,c] for c in CASES]),k))]
                elif role in ('best_tested','best_single'):
                    chosen=[min(available if role=='best_tested' else singleton,key=lambda k:(-avg(k),k))]
                else:
                    chosen=[lock_row[role]]
                all_rows.append(dict(model=model,width=width,role=role,key=';'.join(chosen),
                                     paths=';'.join(paths(k) for k in chosen),
                                     tpr=float(np.mean([avg(k) for k in chosen])),
                                     auroc=float(np.mean([avg(k,'auroc') for k in chosen])),
                                     frozen_tpr=float(np.mean([avg(k,'frozen_hits') for k in chosen])),
                                     frozen_fp=float(np.mean([int(metrics[model,k,CASES[0]]['frozen_fp']) for k in chosen]))))
    write(out/'comparison.csv',all_rows)
    write(out/'all_single_blocks.csv',singles)
    return all_rows,singles


def report(out,cfg,split,discovered,comparison,singles,stats):
    def at(m,w,r):
        return next(x for x in comparison if (x['model'],x['width'],x['role'])==(m,w,r))
    lines=['# CSRD 自动发现计算块与部署选层','',
           '候选来自计算块结构和真实前向轨迹。重复模块取块末输出，扁平深度可分离卷积取逐点卷积后的激活，'
           '普通扁平卷积取卷积后的激活。分类线性层输入也参与；完全重复的池化特征只保留一份。'
           '不同正常输入批次的发现结果一致。','',
           f"自动参考每类 {cfg['reference_count']} 张。用 {len(split['development'])} 张正常原图做三折选层、"
           f"{len(split['calibration'])} 张正常图定阈值、{len(split['evaluation'])} 张正常图及其配套缓存评价。"
           '缓存只在冻结选择以后读取。沿用前期评价场景，本轮为同数据探索。','',
           '| 分类器 | 发现位置数 | 去重后可用数 | 历史四阶段在新候选中的编号 |',
           '|---|---:|---:|---|']
    for model in MODELS:
        v=discovered[model]
        lines.append(f"| {MODEL[model]} | {len(v['found'])} | {len(v['retained'])} | {' / '.join(v['historical_ids'])} |")
    check=discovered['aconvnet_structure_only']
    lines.append(f"| AConvNet | {len(check['found'])} | {len(check['returned_dims'])} | 不适用 |")
    lines += ['', '## 同误报检出对比','',
              '固定正常图误报 97 张。每格是四种缓存条件的平均 TPR。全块和四阶段共用搜索规则、参考库和同一总维数。'
              '单块或组合的评价上界是事后诊断。','',
              '| 分类器 | 维数 | 全块自动选择 | 旧四阶段自动选择 | 原三阶段固定 | 随机均值 | 最强已测单块 | 已测组合上界 |',
              '|---|---:|---|---|---:|---:|---|---|']
    for model in MODELS:
        for w in cfg['candidate_widths']:
            cells=[]
            for role in ('auto','coarse','coarse_fixed','random_mean','best_single','best_tested'):
                r=at(model,w,role)
                val=f"{r['tpr']:.2%}"
                cells.append(val if role in ('random_mean','coarse_fixed') else f"{r['key'].split('/')[1]} · {val}")
            lines.append(f"| {MODEL[model]} | {w} | "+" | ".join(cells)+" |")
    lines += ['', '## 实际模块、冻结阈值和单块排序','',
              '| 分类器 | 维数 | 全块自动选择模块 | 报警线冻结后误报 / 检出率 | 固定原三阶段误报 / 检出率 | 单块代理排名相关 | 最强单块是否属于历史四点 |',
              '|---|---:|---|---:|---:|---:|---|']
    for model in MODELS:
        for w in cfg['candidate_widths']:
            a,b=[at(model,w,x) for x in ('auto','coarse_fixed')]
            r=[x for x in singles if (x['model'],x['width'])==(model,w)]
            rho=spearmanr([x['proxy_tpr'] for x in r],[x['matched_tpr'] for x in r]).statistic
            best=max(r,key=lambda x:x['matched_tpr'])
            lines.append(f"| {MODEL[model]} | {w} | {a['paths']} | {a['frozen_fp']:.0f} / {a['frozen_tpr']:.2%} | "
                         f"{b['frozen_fp']:.0f} / {b['frozen_tpr']:.2%} | {rho:+.2f} | {'是' if best['historical'] else '否'} |")
    lines += ['', '![全块发现结果](all_blocks.png)','',
              f"复查 {stats['normal_arrays']} 条正常选层分数数组、{stats['evaluation_metrics']} 条缓存指标、"
              f"{stats['paired_comparisons']} 条配对结果。", '',
              '- [模块发现与去重](discovered.json)',
              '- [全块和四阶段搜索路径及选择锁](locked_before_cache.json)',
              '- [总对照和 AUROC](comparison.csv)',
              '- [全部单块与实际层名](all_single_blocks.csv)',
              '- [逐条件指标](evaluation.csv)',
              '- [逐图增减与场景区间](paired.csv)',
              '- [独立核对](independent_check.json)','']
    demo_path = out / 'aconvnet_clean_demo.json'
    if demo_path.exists():
        demo = json.loads(demo_path.read_text(encoding='utf-8'))
        alarms, total = demo['normal_alarms'], demo['n_evaluation']
        lines.extend([
            '## AConvNet 无历史层表装配验证',
            '',
            f"正常图流程选中 {demo['choices']['auto']}，独立校准后在 {total:,} 张正常评价图中报警 {alarms} 张"
            f"（{alarms / total:.2%}）。此处报告正常图推理结果。",
            '',
            '- [装配配置及结果](aconvnet_clean_demo.json)',
            '',
        ])
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def plot(out,cfg,singles):
    fig,axes=plt.subplots(1,len(MODELS),figsize=(12,3.5),sharey=True)
    w=cfg['candidate_widths'][0]
    for model,ax in zip(MODELS,axes,strict=True):
        rows=[r for r in singles if (r['model'],r['width'])==(model,w)]
        values=[100*r['matched_tpr'] for r in rows]
        ax.plot(range(len(values)),values,'o-',color='#2a7e8b',label='Automatically discovered')
        old=[i for i,r in enumerate(rows) if r['historical']]
        ax.scatter(old,[values[i] for i in old],color='#c36c47',marker='D',s=40,label='Previous layer points')
        ax.set_title(MODEL[model])
        ax.set_xticks(range(len(rows)),[r['key'].split('/')[1] for r in rows],rotation=60,fontsize=8)
        ax.grid(axis='y',color='#e9e9e9')
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncols=2,frameon=False)
    axes[0].set_ylabel(f'{w}D mean TPR at 5% FPR (%)')
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(out/'all_blocks.png',dpi=185,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out=parser.parse_args().run
    cfg=yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    split,lock,discovery=[read(out/f'{k}.json') for k in ('split','locked_before_cache','discovered')]
    evaluation,normal,paired=[csv_rows(out/f'{k}.csv') for k in ('evaluation','normal_search','paired')]
    lookup,stats=verify(out,cfg,split,lock,discovery,evaluation,normal,paired)
    comparison,singles=aggregate(out,cfg,lock,discovery,lookup,normal)
    report(out,cfg,split,discovery,comparison,singles,stats)
    plot(out,cfg,singles)
    print(stats,flush=True)


if __name__=='__main__':
    main()
