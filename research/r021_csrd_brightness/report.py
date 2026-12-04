"""Recount and report the paired brightness experiments."""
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
from layer_evidence import CASES, MODELS, bootstrap, read

DISPLAY = dict(zip(MODELS,('ResNet18','MobileNetV1','ViT-Tiny/16'),strict=True))
CONTROL = ('gain_0.88','mean_0.88','contrast_0.88','shift_-4')
CONTROL_LABEL = ('亮度乘 0.88','只降低均值','只降低对比度','平移 4 像素')


def load_csv(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def auc(negative,positive):
    order = rankdata(np.r_[negative,positive])
    n,m = len(negative),len(positive)
    return (order[n:].sum()-m*(m+1)/2)/(n*m)


def verify(out, data, split, cfg):
    cal,ev = [np.asarray(split[x]) for x in ('calibration','evaluation')]
    counts = dict(dose=0,decomposition=0,intervention_normal=0,intervention_attack=0)
    for model in MODELS:
        with np.load(out/f'{model}.npz',allow_pickle=False) as z:
            truth,pred = z['labels'],z['pred__clean']
            for row in data['dose']:
                if row['model']!=model:
                    continue
                case = row['condition']
                cut = float(row['threshold'])
                normal,fixed = z[f'{case}__natural']>cut,z[f'{case}__fixed_class']>cut
                same = pred[ev]==z[f'pred__{case}'][ev]
                assert np.count_nonzero(normal)==int(row['normal_alarm'])
                assert np.count_nonzero(fixed)==int(row['fixed_class_alarm'])
                assert np.count_nonzero(same&normal)==int(row['alarm_same_label'])
                assert np.count_nonzero(~same)==int(row['changed_label'])
                assert np.isclose(np.mean(z[f'pred__{case}'][ev]==truth[ev]),float(row['accuracy']))
                counts['dose'] += 1
            for row in data['decomposition']:
                if row['model']!=model:
                    continue
                case,c = row['condition'],row['cohort']
                q = {k:z[f'{case}__{k}'] for k in ('same_joint','clean_joint','dark_independent',
                     'clean_independent','dark_shared_gap','clean_shared_gap','locked')}
                same = pred[ev]==z[f'pred__{case}'][ev]
                threshold = np.sort(z['original_all'][cal])[int(np.ceil((len(cal)+1)*(1-cfg['target_fpr'])))-1]
                new = (q['same_joint']>threshold)&(q['clean_joint']<=threshold)
                take = np.ones(len(ev),dtype=bool) if c=='all' else same if c=='unchanged_label' else (new&same)
                assert int(row['n'])==np.count_nonzero(take)
                diff = q['same_joint']-q['clean_joint']
                for value, key in (
                    (diff,'joint_mean_increase'),
                    (np.mean(q['dark_independent']-q['clean_independent'],axis=1),'independent_mean_increase'),
                    (q['dark_shared_gap']-q['clean_shared_gap'],'shared_extra_mean_increase'),
                    (q['locked']-q['same_joint'],'refit_relief'),
                ):
                    assert np.isclose(value[take].mean(),float(row[key]))
                counts['decomposition'] += 1
            for kind in ('intervention_normal','intervention_attack'):
                for row in data[kind]:
                    if row['model']!=model:
                        continue
                    role,case = row['role'],row['condition']
                    clean = z[f'{role}__clean']
                    cutoff = np.sort(clean[len(cal):])[-1-int(cfg['target_fpr']*len(ev))]
                    frozen = np.sort(clean[:len(cal)])[int(np.ceil((len(cal)+1)*(1-cfg['target_fpr'])))-1]
                    val = z[f'{role}__{case}'][len(cal):]
                    if kind=='intervention_attack':
                        all_auc = auc(clean[len(cal):],val)
                        val = val[(pred[ev]==truth[ev])&(z[f'pred__{case}'][ev]!=truth[ev])]
                        assert np.isclose(auc(clean[len(cal):],val),float(row['auroc']))
                        assert np.isclose(all_auc,float(row['auroc_all']))
                    field = 'alarm' if kind=='intervention_normal' else 'hits'
                    assert len(val)==int(row['n'])
                    assert np.count_nonzero(val>cutoff)==int(row[f'matched_{field}'])
                    assert np.count_nonzero(val>frozen)==int(row[f'frozen_{field}'])
                    counts[kind] += 1
    assert all(v==len(data[k]) for k,v in counts.items())
    (out/'independent_check.json').write_text(json.dumps(dict(status='passed',**counts),indent=2)+'\n',encoding='utf-8')
    return counts


def compare_interventions(out, split, cfg):
    cal,ev = [np.asarray(split[x]) for x in ('calibration','evaluation')]
    rows = []
    roles = ('brightness_drop1','brightness_drop3','random_drop3_17','random_drop3_29',
             'random_drop3_43','pca_no_axis_whitening')
    for model in MODELS:
        with np.load(out/f'{model}.npz',allow_pickle=False) as z:
            cuts = {name:np.sort(z[f'{name}__clean'][len(cal):])[-1-int(cfg['target_fpr']*len(ev))]
                    for name in ('original',*roles)}
            truth,pred,scene = z['labels'][ev],z['pred__clean'][ev],z['scenes'][ev]
            for condition in ('gain_0.88','gain_0.94','gain_1.12','mean_0.88','contrast_0.88','shift_-4',*CASES):
                keep = (pred==truth)&(z[f'pred__{condition}'][ev]!=truth) if condition in CASES else np.ones(len(ev),bool)
                baseline = z[f'original__{condition}'][len(cal):][keep]>cuts['original']
                for role in roles:
                    after = z[f'{role}__{condition}'][len(cal):][keep]>cuts[role]
                    delta = after.astype(float)-baseline
                    low, high = bootstrap(delta,scene[keep],cfg['bootstrap_repeats'],cfg['seed'])
                    rows.append(dict(model=model,condition=condition,role=role,n=int(keep.sum()),
                                     eliminated=int(np.count_nonzero(baseline&~after)),
                                     added=int(np.count_nonzero(after&~baseline)),change=float(delta.mean()),
                                     ci_low=low,ci_high=high))
    with (out/'paired_intervention.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(out,dose,decomp,normals):
    fig, axes = plt.subplots(1,2,figsize=(10.4,4.1))
    colors = ('#227d86','#ba602d','#7555a0')
    for model,color in zip(MODELS,colors,strict=True):
        rows = [r for r in dose if r['model']==model and r['condition'].startswith('gain_')]
        points = [(float(r['condition'].split('_')[1]),100*int(r['normal_alarm'])/int(r['n'])) for r in rows]
        baseline = next(r for r in normals if (r['model'],r['role'],r['condition'])==(model,'original','clean'))
        points.append((1.,100*int(baseline['frozen_alarm'])/int(baseline['n'])))
        gains,rates = zip(*sorted(points))
        axes[0].plot(gains,rates,'o-',label=DISPLAY[model],color=color)
    axes[0].set(xlabel='Image intensity multiplier',ylabel='False alarm rate (%)',title='Fixed clean thresholds')
    axes[0].axvline(1,color='#bcbcbc',linewidth=.9)
    decomp = [next(r for r in decomp if (r['model'],r['condition'],r['cohort'])==
                   (m,'gain_0.88','new_alarm_unchanged_label')) for m in MODELS]
    indiv = np.array([100*float(r['independent_mean_increase'])/float(r['joint_mean_increase']) for r in decomp])
    x = np.arange(len(MODELS))
    axes[1].bar(x,indiv,label='Within-layer increase',color='#2e8588')
    axes[1].bar(x,100-indiv,bottom=indiv,label='Extra from sharing weights',color='#d4a783')
    axes[1].set(ylabel='Share of mean score increase (%)',title='New alarms after 0.88×, unchanged label')
    axes[1].set_xticks(x,list(DISPLAY.values()))
    for ax in axes:
        ax.grid(axis='y',color='#e4e4e4',alpha=.6)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'dose_and_decomposition.png',dpi=185,facecolor='white')
    plt.close(fig)


def build_report(out, data, counts):
    dose,dec,att,normal,energy = [data[k] for k in (
        'dose','decomposition','intervention_attack','intervention_normal','direction_energy')]
    def lookup(rows,**keys):
        return next(r for r in rows if all(r[k]==v for k,v in keys.items()))
    lines = ['# CSRD 将正常亮度变化判为异常的原因诊断','',
             '原版为 L2+L3+L4 等权、每层 32 维、每类 64 张训练参考。复用固定分类器和已有缓存。'
             '每种方法用 243 张场景互斥正常图校准，在 1,940 张 15° 图上评价。评价集此前用于配置研究。'
             '图像亮度指已转换的开方幅度图像中灰度像素的乘性变化。','',
             '## 控制分类标签与像素改动','',
             '“固定参考类”用原图预测类别选择参考库。只降均值为逐图平移灰度均值到原值的 0.88 倍；'
             '只降对比度为在原均值周围缩小变化到 0.88 倍。两者在裁剪前的变化量相加等于直接乘 0.88。'
             '识别准确率始终用分类器正常预测计算。','',
             '| 模型 | 正常变换 | 像素改动 RMS | 分类准确率 | 原阈值下误报数 | 固定参考类后的误报数 | 预测没变时误报数 / 样本数 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for case,label in zip(CONTROL,CONTROL_LABEL,strict=True):
            row = lookup(dose,model=model,condition=case)
            lines.append(f"| {DISPLAY[model]} | {label} | {float(row['rms_pixel_change']):.4f} | "
                         f"{float(row['accuracy']):.2%} | {row['normal_alarm']} | {row['fixed_class_alarm']} | "
                         f"{row['alarm_same_label']} / {row['n_same_label']} |")
    lines += ['', '同样幅度的变暗和变亮分开报告。表格内是冻结阈值的误报张数。', '',
              '| 模型 | 原图 | −3% | −6% | −12% | +12% |',
              '|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        base = lookup(normal,model=model,role='original',condition='clean')['frozen_alarm']
        cells = [lookup(dose,model=model,condition=c)['normal_alarm'] for c in
                 ('gain_0.97','gain_0.94','gain_0.88','gain_1.12')]
        lines.append(f"| {DISPLAY[model]} | {base} | "+" | ".join(cells)+" |")
    lines += ['', '![剂量曲线和异常来源分解](dose_and_decomposition.png)', '',
              '## 误差增加出在哪一层','',
              '同一套参考身份下，共享分数等于各层分别取最优的平均代价，加上要求共用权重的额外代价。'
              '下表仅统计乘 0.88 后新报警、预测类别仍与原图一致的图。所有增量为组内均值；'
              '最右表示重新允许优化权重，相比锁死原图权重能追回的代价。','',
              '| 模型 | 图数 | 总分增量 | 独立拟合增量 | 共享额外增量 | L2 / L3 / L4 对独立增量的贡献 | 重拟合追回 |',
              '|---|---:|---:|---:|---:|---|---:|']
    for model in MODELS:
        row = lookup(dec,model=model,condition='gain_0.88',cohort='new_alarm_unchanged_label')
        contributions = ' / '.join(f"{float(row[f'l{i}_contribution']):.4f}" for i in (2,3,4))
        lines.append(f"| {DISPLAY[model]} | {row['n']} | {float(row['joint_mean_increase']):.4f} | "
                     f"{float(row['independent_mean_increase']):.4f} | {float(row['shared_extra_mean_increase']):.4f} | "
                     f"{contributions} | {float(row['refit_relief']):.4f} |")
    lines += ['', '## 干预亮度方向后发生什么','',
              '用训练图亮度 0.90 与 1.10 的配对差异学习每层方向。投影同时应用到待测特征和原始参考图特征，'
              '参考图的身份、分类器和预测类别保持固定。每种分数独立重定阈值。'
              '同误报 TPR 在未改原图上固定误报 97 张，亮度与该行缓存的冻结误报与检出率由独立正常阈值计算。'
              'PCA 统一缩放使用原主成分，但取消逐主成分标准化，改为按整层均方标准差缩放。','',
              '| 模型 | 方法 | 原图冻结误报数 | 变暗冻结误报数 | 变暗同误报阈值报警数 | 缓存平均 AUROC | 缓存平均同误报 TPR | 缓存平均冻结 TPR |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    roles = ['original','brightness_drop1','brightness_drop3','random_drop3_17','random_drop3_29',
             'random_drop3_43','pca_no_axis_whitening']
    labels = ['原版','去掉亮度方向 1 个','去掉亮度方向 3 个','去掉随机方向 3 个（17）',
              '去掉随机方向 3 个（29）','去掉随机方向 3 个（43）','PCA 统一缩放']
    for model in MODELS:
        for role,label in zip(roles,labels,strict=True):
            bright = lookup(normal,model=model,role=role,condition='gain_0.88')
            base = lookup(normal,model=model,role=role,condition='clean')
            atk = [r for r in att if r['model']==model and r['role']==role]
            avg_auc = float(np.mean([float(r['auroc']) for r in atk]))
            avg_matched = float(np.mean([int(r['matched_hits'])/int(r['n']) for r in atk]))
            avg_frozen = float(np.mean([int(r['frozen_hits'])/int(r['n']) for r in atk]))
            lines.append(f"| {DISPLAY[model]} | {label} | {base['frozen_alarm']} | {bright['frozen_alarm']} | "
                         f"{bright['matched_alarm']} | {avg_auc:.4f} | {avg_matched:.1%} | {avg_frozen:.1%} |")
    lines += ['', '亮度投影移除的特征差异能量占比，各表格值为每组的样本中位数。', '',
              '| 模型 | 变暗，训练所得方向 | 变暗，随机方向 | PGD 4/255，训练所得方向 | AutoAttack 4/255，训练所得方向 |',
              '|---|---:|---:|---:|---:|']
    for model in MODELS:
        cells = [float(lookup(energy,model=model,condition=c,direction=k)['median_fraction'])
                 for c,k in (('gain_0.88','learned'),('gain_0.88','random'),('pgd_4_255','learned'),
                             ('autoattack_4_255','learned'))]
        lines.append(f"| {DISPLAY[model]} | "+" | ".join(f'{x:.1%}' for x in cells)+" |")
    lines += ['', f"独立复算通过 {sum(counts.values())} 行指标。", '',
              '- [亮度剂量、预测变化和固定类别明细](dose.csv)',
              '- [逐层及共享部分的分解](decomposition.csv)',
              '- [干预后的正常报警](intervention_normal.csv)',
              '- [干预后的缓存检测](intervention_attack.csv)',
              '- [干预前后逐图比较及场景重采样区间](paired_intervention.csv)',
              '- [亮度方向和随机方向的能量占比](direction_energy.csv)',
              '- [独立复算](independent_check.json)', '']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out = parser.parse_args().run
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    data = {k:load_csv(out/f'{k}.csv') for k in ('dose','decomposition','intervention_attack',
                                               'intervention_normal','direction_energy')}
    split = read(out/'split.json')
    counts = verify(out,data,split,cfg)
    compare_interventions(out,split,cfg)
    build_report(out,data,counts)
    make_plot(out,data['dose'],data['decomposition'],data['intervention_normal'])
    print(counts,flush=True)


if __name__=='__main__':
    main()
