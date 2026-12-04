"""Recount the saved configuration results and write comparison tables."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/r018_aspect_reference'))
from layer_evidence import CASES, MODELS, read

MODEL = dict(zip(MODELS, ('ResNet18','MobileNetV1','ViT-Tiny/16'),strict=True))
CASES_ZH = dict(zip(CASES, ('PGD 4/255','PGD 8/255','AutoAttack 4/255','AutoAttack 8/255'),strict=True))
ROLES = {'original':'原版', 'tuned':'开发集选出的共享版', 'shared64':'共享 64 维',
         'single64':'单层 64 维','shared96':'共享 96 维','single96':'单层 96 维'}


def csv_rows(file):
    with file.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def auc_recount(neg,pos):
    ranks = rankdata(np.r_[neg,pos])
    m = len(pos)
    return (ranks[len(neg):].sum()-m*(m+1)/2)/(len(neg)*m)


def verify(run, split, cfg, eval_rows, paired_rows, normal_rows, audits):
    evaluations = {(row['model'],row['role'],row['condition']):row for row in eval_rows}
    counts = dict(evaluation=0,paired=0,normal=0,bank_rows=0)
    cal, ev = [np.asarray(split[k]) for k in ('calibration','evaluation')]
    for model in MODELS:
        with np.load(run/f'{model}.npz',allow_pickle=False) as bank:
            scores = {k:bank[f'{k}__score'] for k in audits[model]['locked']}
            truths, pred = bank['labels'], bank['predictions']
            positive = (pred[0,ev] == truths[ev]) & (pred[1:,ev] != truths[ev])
            for role, score in scores.items():
                clean = score[0,len(cal):]
                fixed = np.sort(score[0,:len(cal)])[int(np.ceil((len(cal)+1)*(1-cfg['target_fpr'])))-1]
                matched = np.sort(clean)[-1-int(len(ev)*cfg['target_fpr'])]
                for i, case in enumerate(CASES):
                    row = evaluations[model,role,case]
                    change = score[i+1,len(cal):][positive[i]]
                    assert len(change)==int(row['n_success'])
                    assert np.isclose(auc_recount(clean,change),float(row['auroc']))
                    assert np.isclose(auc_recount(clean,score[i+1,len(cal):]),float(row['auroc_all']))
                    assert np.isclose(fixed,float(row['frozen_threshold']))
                    for typ, limit in (('frozen',fixed),('matched',matched)):
                        assert np.count_nonzero(clean>limit)==int(row[f'{typ}_fp'])
                        assert np.count_nonzero(change>limit)==int(row[f'{typ}_hit'])
                    counts['evaluation'] += 1
            for row in [p for p in paired_rows if p['model']==model]:
                i = CASES.index(row['condition'])
                flags = []
                for role in (row['candidate'],row['baseline']):
                    score = scores[role]
                    limit = np.sort(score[0,len(cal):])[-1-int(len(ev)*cfg['target_fpr'])]
                    flags.append(score[i+1,len(cal):][positive[i]]>limit)
                a,b = flags
                assert (np.count_nonzero(a&~b),np.count_nonzero(b&~a))==(int(row['gained']),int(row['lost']))
                counts['paired'] += 1
            for row in [p for p in normal_rows if p['model']==model]:
                role, case = row['role'],row['normal_case']
                cut = float(evaluations[model,role,CASES[0]]['frozen_threshold'])
                clean = scores[role][0,len(cal):]>cut
                changed = clean if case=='clean_15' else bank[f'{role}__{case}']>cut
                assert np.count_nonzero(changed)==int(row['false_positives'])
                if case != 'clean_17':
                    assert np.count_nonzero(changed&~clean)==int(row['new_fp'])
                    assert np.count_nonzero(clean&~changed)==int(row['removed_fp'])
                counts['normal'] += 1
        for ids in read(run/f'{model}_reference_ids.json').values():
            for row in ids:
                assert len(set(row))==len(row)
                counts['bank_rows'] += 1
    assert (counts['evaluation'],counts['paired'],counts['normal'])==(len(eval_rows),len(paired_rows),len(normal_rows))
    (run/'independent_check.json').write_text(json.dumps(dict(status='passed',**counts),indent=2)+'\n',encoding='utf-8')
    return evaluations,counts


def rate(row,name='matched'):
    return int(row[f'{name}_hit'])/int(row['n_success'])


def average(evaluations,model,role,fn=rate):
    return float(np.mean([fn(evaluations[model,role,case]) for case in CASES]))


def check_archived_original(run, archive, split, cfg):
    """Score the saved original reference seed under this run's split and labels."""
    earlier = yaml.safe_load((archive/'config.yaml').read_text(encoding='utf-8'))
    reference = earlier['csrd']
    if (reference['stages'],reference['pca_dim'],reference['references_per_class'],reference['eta']) != (
        [2,3,4],32,cfg['reference_count'],cfg['eta']
    ) or Path(earlier['evaluation_cache']).name != Path(cfg['cache']).name:
        raise ValueError('Archived CSRD does not match the fixed experiment structure')
    cal, ev = [np.asarray(split[k]) for k in ('calibration','evaluation')]
    values = []
    for model in MODELS:
        with np.load(run/f'{model}.npz',allow_pickle=False) as current, np.load(
            archive/model/'clean_scores.npz',allow_pickle=False
        ) as clean:
            truth, predictions = current['labels'], current['predictions']
            if not np.array_equal(clean['labels'],truth):
                raise ValueError(f'Archived normal labels disagree: {model}')
            clean_disagreements = int(np.count_nonzero(clean['clean_predictions']!=predictions[0]))
            if clean_disagreements > 1:
                raise ValueError(f'Archived normal predictions differ materially: {model}')
            old_scores = clean['CSRD_test']
            comparable = old_scores[ev]
            limit = np.sort(comparable)[-1-int(len(ev)*cfg['target_fpr'])]
            frozen = np.sort(old_scores[cal])[int(np.ceil((len(cal)+1)*(1-cfg['target_fpr'])))-1]
            for i, case in enumerate(CASES,1):
                with np.load(archive/model/f'{case}_scores.npz',allow_pickle=False) as data:
                    if not np.array_equal(data['predictions'],predictions[i]):
                        raise ValueError(f'Archived cached predictions mismatch: {model}/{case}')
                    ids = ev[(predictions[0,ev]==truth[ev]) & (predictions[i,ev]!=truth[ev])]
                    score = data['CSRD'][ids]
                    values.append(dict(model=model,condition=case,archive_seed=earlier['seed'],
                                       clean_prediction_disagreements=clean_disagreements,n_success=len(ids),
                                       auroc=auc_recount(comparable,score),matched_hit=int((score>limit).sum()),
                                       frozen_hit=int((score>frozen).sum()),
                                       frozen_fp=int((comparable>frozen).sum())))
    with (run/'archived_original_seed.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    return values


def simple_config(spec):
    layers = '+'.join('H' if i==4 else f'L{i+1}' for i in spec['layers'])
    weights = '/'.join(f'{w:g}' for w in spec['weights'])
    total = sum(spec['dims'])
    effective = sum(n for n,w in zip(spec['dims'],spec['weights'],strict=True) if w>0)
    dimensions = f'{total} 维' if effective==total else f'有效 {effective}/{total} 维'
    return f"{layers}，{dimensions}，权重 {weights}，每类 {spec['refs']} 张"


def build_report(run, split, cfg, audits, stage, evaluations, paired, normal, counts, archived):
    text = [
        '# MSTAR v3 原版 CSRD 配置实验', '',
        f"按原始场景分为开发 {len(split['development'])} 张、阈值校准 {len(split['calibration'])} 张、"
        f"评价 {len(split['evaluation'])} 张。沿用三套冻结分类器和 12 组已有缓存。"
        '评价集曾用于早期机制分析。全网格只在开发集筛选，评价集用于冻结配置、预先确定的单因素对照和正常条件测试。', '',
        '## 层组合与维数', '',
        '固定每类 64 张参考，分别搜索总 64 和 96 维。四个阶段穷举非空组合，其中单层还允许用分类头输入。'
        '共享组合共用一批训练参考；单层允许在自己的特征内选参考。经验 ROC 统一误报 97 张。'
        '每格先列入选配置，再列四组的 TPR 均值。', '',
        '| 模型 | 单层 64 维 | 共享 64 维 | 单层 96 维 | 共享 96 维 | 全部调整后 |',
        '|---|---|---|---|---|---|',
    ]
    for model in MODELS:
        cells = []
        for role in ('single64','shared64','single96','shared96','tuned'):
            spec = audits[model]['locked'][role]
            cells.append(f"{simple_config(spec)} · {average(evaluations,model,role):.1%}")
        text.append(f"| {MODEL[model]} | "+" | ".join(cells)+" |")
    text += ['', '## 原版、调整版与强单层的逐条件对照', '',
             '原版固定为 L2+L3+L4、每层 32 维、等权、每类 64 张参考。TPR 只计入原图判对且缓存图判错的配对样本。'
             '调整版是仅在开发集选出的共享配置。括号内为 AUROC。', '',
             '| 模型 | 条件 | 错判数 | 原版 TPR（AUROC） | 调整版 TPR（AUROC） | 单层 96 TPR（AUROC） | 调整版较原版新增 / 丢失 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for case in CASES:
            a,b,c = [evaluations[model,role,case] for role in ('original','tuned','single96')]
            p = next(x for x in paired if (x['model'],x['condition'],x['candidate'],x['baseline'])==(model,case,'tuned','original'))
            cells = [f"{rate(x):.1%} ({float(x['auroc']):.4f})" for x in (a,b,c)]
            text.append(f"| {MODEL[model]} | {CASES_ZH[case]} | {a['n_success']} | "+" | ".join(cells)
                        +f" | {p['gained']} / {p['lost']} |")
    text += ['', '独立正常校准阈值下，实际误报和四条件的平均检出率如下。各方法实际误报数不同。', '',
             '| 模型 | 原版误报 / 平均检出率 | 调整版误报 / 平均检出率 | 单层 96 误报 / 平均检出率 |',
             '|---|---:|---:|---:|']
    for model in MODELS:
        cells = []
        for role in ('original','tuned','single96'):
            row = evaluations[model,role,CASES[0]]
            cells.append(f"{row['frozen_fp']} / {row['n_normal']} · {average(evaluations,model,role,lambda x:rate(x,'frozen')):.1%}")
        text.append(f"| {MODEL[model]} | "+" | ".join(cells)+" |")
    text += ['', '## 层权重与参考库的单因素对照', '',
             '每个模型固定开发集选出的 96 维共享结构。先扫最早参与层的相对权重，其余层恒为 1。'
             '再固定开发集选出的层权重，扫每类参考数量。随机组和 64 张代表图组同层、同权重、同数量。'
             '下表是四条件的 TPR 均值。', '',
             '| 模型 | 层权重 0 / 0.5 / 1 / 2 / 4 | 参考张数 16 / 32 / 64 / 128 / 接近256 | 64 张固定随机，三次 |',
             '|---|---|---|---|']
    for model in MODELS:
        weights = ' / '.join(f"{average(evaluations,model,f'weight_{w:g}'):.1%}" for w in cfg['weight_ratios'])
        sizes = ' / '.join(f"{audits[model]['locked'][f'refs_{k}']['refs']}张 {average(evaluations,model,f'refs_{k}'):.1%}"
                           for k in cfg['reference_requests'])
        random = ' / '.join(f"{average(evaluations,model,f'random_{seed}'):.1%}" for seed in cfg['random_seeds'])
        text.append(f"| {MODEL[model]} | {weights} | {sizes} | {random} |")
    if archived:
        text += ['', '## 原版参考选样种子复核', '',
                 f"用同结构、选样种子为 {archived[0]['archive_seed']} 的历史分数重算同一批评价图。"
                 '错判子集使用当前冻结分类器判决，已核对缓存预测完全一致。ResNet18 原图重放有一张与历史判决不同。', '',
                 '| 模型 | 当前种子原版 TPR 均值 | 历史种子原版 TPR 均值 | 开发集选出的共享版 TPR 均值 |',
                 '|---|---:|---:|---:|']
        for model in MODELS:
            old = np.mean([r['matched_hit']/r['n_success'] for r in archived if r['model']==model])
            text.append(f"| {MODEL[model]} | {average(evaluations,model,'original'):.1%} | {old:.1%} | "
                        f"{average(evaluations,model,'tuned'):.1%} |")
        text += ['', '[历史种子逐条件结果](archived_original_seed.csv)']
    text += ['', '![独立评价的单因素曲线](configuration_curves.png)', '',
             '## 正常变化下的误报', '',
             '下表每个数字为误报数。17° 历史验证集用于描述性诊断，与训练集存在场景重叠。其它变换均基于同样的 1,940 张 15° 评价图。'
             '实际阈值固定于 243 张正常校准图。平移采用边界复制；亮度和对比度按配置变化。', '',
             '| 模型 | 方法 | 原图 | 17°验证图 | 亮度 0.88 | 亮度 1.12 | 对比度 0.88 | 对比度 1.12 | 左移4像素 | 右移4像素 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    normal_index = {(r['model'],r['role'],r['normal_case']): r for r in normal}
    names = ('clean_15','clean_17','brightness_0.88','brightness_1.12','contrast_0.88','contrast_1.12',
             'translation_-4','translation_4')
    for model in MODELS:
        for role in ('original','tuned','single96'):
            cells = [normal_index[model,role,k]['false_positives'] for k in names]
            text.append(f"| {MODEL[model]} | {ROLES[role]} | "+" | ".join(cells)+" |")
    n = normal_index[MODELS[0],'original','clean_17']['n']
    overlap = read(run/'acquisition_overlap.json')
    text += ['', f'17° 验证正常图分母为 {n}，其中仅 {len(overlap["disjoint_val_17_ids"])} 张的原始场景不在训练集中。'
             f'其余组的分母为 {len(split["evaluation"])}。分类准确率、同图新增与取消误报在 CSV 内。', '',
             f"独立复算通过 {counts['evaluation']} 条检测结果、{counts['paired']} 条配对结果、"
             f"{counts['normal']} 条正常条件结果和 {counts['bank_rows']} 条训练参考库行。"
             f"开发集共记录 {len(stage)} 条候选配置评估，跨扫描轴可能复用同一配置。", '',
             '- [开发集完整网格](development.csv)',
             '- [评价指标与固定阈值](evaluation.csv)',
             '- [配对增减、场景重采样区间](paired.csv)',
             '- [正常条件的误报和分类准确率](normal_controls.csv)',
             '- [独立复算](independent_check.json)', '']
    if (run/'calibration_probe.md').is_file():
        text.extend(['- [正常成像变化下的阈值复核](calibration_probe.md)',
                     '- [补充阈值结果的独立复算](calibration_probe_independent_check.json)', ''])
    (run/'report.md').write_text('\n'.join(text),encoding='utf-8')


def plot(run, cfg, audits, evaluations):
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    for model,color in zip(MODELS,('#227d86','#bf6235','#7461a4'),strict=True):
        weights = cfg['weight_ratios']
        sizes = cfg['reference_requests']
        actual = [audits[model]['locked'][f'refs_{x}']['refs'] for x in sizes]
        axes[0].plot(weights,[100*average(evaluations,model,f'weight_{x:g}') for x in weights],
                     marker='o',color=color,label=MODEL[model])
        axes[1].plot(actual,[100*average(evaluations,model,f'refs_{x}') for x in sizes],
                     marker='o',color=color,label=MODEL[model])
    axes[0].set_xlabel('Weight of earliest selected layer')
    axes[0].set_title('Change layer weight')
    axes[1].set_xlabel('Actual number of references per class')
    axes[1].set_title('Change reference bank size')
    axes[0].set_ylabel('Mean TPR at 5% false alarms (%)')
    for ax in axes:
        ax.grid(axis='y',color='#e5e5e5')
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncols=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.89))
    fig.savefig(run/'configuration_curves.png',dpi=180,facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--archive-original',type=Path)
    args = p.parse_args()
    out = args.run.resolve()
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    split,audit = [read(out/f'{t}.json') for t in ('split','verification')]
    raw, pairs, normal, stages = [csv_rows(out/f'{t}.csv') for t in ('evaluation','paired','normal_controls','development')]
    assert set(audit)==set(MODELS)
    evaluations,counts = verify(out,split,cfg,raw,pairs,normal,audit)
    archived = check_archived_original(out,args.archive_original,split,cfg) if args.archive_original else []
    build_report(out,split,cfg,audit,stages,evaluations,pairs,normal,counts,archived)
    plot(out,cfg,audit,evaluations)
    print(counts,flush=True)


if __name__=='__main__':
    main()
