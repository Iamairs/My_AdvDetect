"""Report frozen validation-trained IG weights, transfer, and failure diagnostics."""
from __future__ import annotations

import argparse

import numpy as np

from auto_ig import objective
from ig_fusion import MODELS, alarms, area, same_fpr_rule, write_rows, resolve_path, load_config, save_json, sha256_file
from ig_fusion_diagnosis import read_json, read_rows


def source_diagnostics(output,options,locks):
    rows=[]
    for model in options['models']:
        with np.load(output/f'{model}_development.npz',allow_pickle=False) as data:
            for lock in (r for r in locks if r['model']==model and r['protocol']==options['primary_protocol']):
                center,scale=np.array(lock['normal_center']),np.array(lock['normal_scale'])
                for role in ('fit','calibration'):
                    ids=np.array(lock[f'{role}_ids'])
                    i,g=data['I_normal'][ids],data['G_normal'][ids]
                    z=(np.stack([i,g],axis=1)-center)/scale
                    for condition in options['source_protocols'][options['primary_protocol']]:
                        success=data[f'{condition}_success'][ids]
                        ai,ag=data[f'I_{condition}'][ids],data[f'G_{condition}'][ids]
                        az=(np.stack([ai,ag],axis=1)-center)/scale
                        for method in ('csrd','I','G',lock['method']):
                            normal,changed=(dict(csrd=i+g,I=i,G=g).get(method),dict(csrd=ai+ag,I=ai,G=ag).get(method))
                            if method.startswith('auto_'):
                                coefficients=np.array([lock['weight_I'],lock['weight_G']])
                                normal,changed=z@coefficients,az@coefficients
                            boundary,fraction,budget,_=same_fpr_rule(normal,options['target_fpr'])
                            hits=alarms(changed,boundary,fraction)[success]
                            rows.append(dict(model=model,seed=lock['seed'],fold=lock['fold'],role=role,condition=condition,
                                method=method,n_normal=len(ids),n_success=int(success.sum()),n_hit=float(hits.sum()),
                                fpr=budget/len(ids),auroc=area(normal,changed[success]),
                                normal_wrong=int((data['normal_pred'][ids]!=data['labels'][ids]).sum())))
    # Baselines occur once for each automatic method; keep a single row per key.
    unique={tuple(r[k] for k in ('model','seed','fold','role','condition','method')):r for r in rows}
    rows=list(unique.values())
    write_rows(output/'source_diagnostics.csv',rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    output=resolve_path(parser.parse_args().run)
    options=load_config(output/'config.yaml')['auto_ig']
    lockfile=output/'weights_locked.json'
    before=sha256_file(lockfile)
    locks=read_json(lockfile)['weights']
    checked=0
    for model in options['models']:
        with np.load(output/f'{model}_development.npz',allow_pickle=False) as data:
            for lock in (r for r in locks if r['model']==model):
                fit,cal=np.array(lock['fit_ids']),np.array(lock['calibration_ids'])
                assert not np.intersect1d(data['scenes'][fit],data['scenes'][cal]).size
                clean=np.stack([data['I_normal'],data['G_normal']],axis=1)
                center,upper=np.quantile(clean[fit],options['normal_scale_quantiles'],axis=0)
                scale=np.maximum(upper-center,1e-8)
                np.testing.assert_allclose(center,lock['normal_center'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(scale,lock['normal_scale'],rtol=0,atol=1e-12)
                positives=[]
                for c in options['source_protocols'][lock['protocol']]:
                    ids=fit[data[f'{c}_success'][fit]]
                    values=np.stack([data[f'I_{c}'][ids],data[f'G_{c}'][ids]],axis=1)
                    positives.append((values-center)/scale)
                value=objective(lock['weight_I'],(clean[fit]-center)/scale,positives,lock['fraction'],
                                lock['prior_I'],options['regularization'],options['pairwise_margin'])
                np.testing.assert_allclose(value,lock['loss'],rtol=0,atol=1e-12)
                assert 0<=lock['weight_I']<=1 and abs(lock['weight_I']+lock['weight_G']-1)<1e-12
                checked+=1
    save_json(output/'weight_verification.json',dict(status='passed',weight_models=checked,
        checks=['validation-only scale reconstruction','source-only objective reconstruction',
                'monotone simplex weights','fit/calibration scene separation']))
    assert read_json(output/'verification.json')['status']=='passed'
    rows=read_rows(output/'summary.csv');metrics=read_rows(output/'metrics.csv');pairs=read_rows(output/'paired.csv')
    source=source_diagnostics(output,options,locks)
    def primary(r):return int(r['seed'])==options['split_seeds'][0] and int(r['fold'])==options['primary_fold'] and r['protocol']==options['primary_protocol']
    def result(model,method):return next(r for r in rows if r['model']==model and r['method']==method and primary(r))
    def weight(model,method):return next(r for r in locks if r['model']==model and r['method']==method and primary(r))
    def gamma(r):
        return '仅 G' if r['raw_coefficient_I']==0 else f"{r['raw_coefficient_G']/r['raw_coefficient_I']:.3f}"
    methods=options['methods']
    lines=['# 验证集学习 I、G 自动权重：实验结果', '',
        '本轮先在 17° 验证图上生成新的开发攻击，再拟合权重并锁定报警阈值，最后重放 15° 官方测试缓存。权重拟合没有读取官方测试图或测试攻击。历史测试缓存已经在此前多轮探索中查看过，本轮仍不宣称是新的盲测。', '',
        '[预定清单与原理](自动IG权重实验清单.md)', '',
        '## 怎样自动确定权重', '',
        '先用正常拟合图的中位数和 95% 分位差统一 I、G 单位，形成 zI、zG。只学习一个数 w，分数为 w*zI+(1-w)*zG，权重非负。每个分类器拟合一次后，对它的全部测试攻击使用同一个权重。', '',
        '主方法关注最容易误报的 5% 正常拟合图，降低它们排到成功开发攻击前面的软排序损失。开发 PGD 的 4/255、8/255 两组损失等权；使用固定 0.01 的正则将权重轻微拉回原始 I+G 对应值。另有使用全部正常拟合图的 full-AUC 风险对照。连续优化只看开发损失，未根据测试 AUROC 或检出率搜索。', '',
        r'\[\min_{0\leq w\leq1}\frac{1}{|\mathcal B|}\sum_{b\in\mathcal B}\frac{1}{k m_b}\sum_{i\in\operatorname{Top}_k(s_w(N))}\sum_{j=1}^{m_b}\log(1+\exp(1+s_w(N_i)-s_w(A_{b,j})))+0.01(w-w_0)^2.\]', '',
        '其中 k=ceil(0.05×正常拟合数)，A 只包含该开发预算上原图判对且攻击后判错的输出。softplus 与 top-k 聚合给出凸代理目标，数值上也检查了凸性和连续解相对源数据检查网格的最优性。它优化低误报范围的代理排序风险，不保证精确最大化某一个检出率点。', '',
        '目标设计参考 [ICML 2013 partial AUC](https://proceedings.mlr.press/v28/narasimhan13.html) 和 [ICML 2022 AUC meets DRO](https://proceedings.mlr.press/v162/zhu22g.html)。本轮为两分量简化实现，不宣称完整复现上述算法。', '',
        '## 数据和划分', '',
        '五个模型均使用原验证集的同一批 200 张 17° 图，新生成 PGD 4/255、8/255，20 步、步长预算的四分之一、随机起点。每模型按 ParentScene 三折分开权重拟合与正常阈值校准，使用三个预定种子。主结果提前固定为 4210 的折 0，主源协议为两预算共同拟合；其他折、种子和单预算源协议全部保留，不挑最好的结果。', '',
        '这 200 张验证图与官方测试场景完全不重叠。但原分类器训练/验证划分不是场景独立：开发池有 163 个 ParentScene，其中 162 个出现在原正常训练集。沿用冻结模型和参考库，明确保留这个既有条件。', '',
        '每个模型在 2,425 张官方正常图和四组攻击缓存上评价。AutoAttack 不参与权重学习。ROC 比较每种方法均有 121/2425≈4.9897% 的期望正常误报预算；阈值处若有并列则显式内插。这不是部署阈值。真正报警阈值只用独立 17° 正常校准图确定，迁移后的实际误报另表。与前轮“15° 场景三折”的评估口径不同，不能直接相减两轮表格。', '',
        '## 主划分结果：成功攻击检出率', '',
        '| 分类器 | 原版 CSRD | I 单独 | G 单独 | 固定尾分数求和 | 自动低误报权重 | 自动全 AUC 权重 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in options['models']:
        lines.append('| '+' | '.join([MODELS[model],*[f"{float(result(model,m)['tpr']):.2%}" for m in methods]])+' |')
    lines+=['', '## 主划分 AUROC（成功输出／全部攻击输出）', '',
        '| 分类器 | 原版 CSRD | I 单独 | G 单独 | 固定尾分数求和 | 自动低误报权重 | 自动全 AUC 权重 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in options['models']:
        lines.append('| '+' | '.join([MODELS[model],*[f"{float(result(model,m)['auroc']):.4f}／{float(result(model,m)['auroc_all']):.4f}" for m in methods]])+' |')
    lines+=['', '## 学到了什么权重', '',
        '标准化权重作用在 zI、zG 上，不能把它直接当成原始 I、G 的系数。最后一列换回原始单位，分数排序等价于 I+该系数×G，原版该系数为 1。', '',
        '| 分类器 | 标准化 I 权重 | 标准化 G 权重 | 原始单位 G 相对系数 | 拟合正常数 | 校准正常数 | PGD4/PGD8 成功开发数 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for model in options['models']:
        r=weight(model,'auto_low_fpr')
        lines.append(f"| {MODELS[model]} | {r['weight_I']:.4f} | {r['weight_G']:.4f} | {gamma(r)} | {r['fit_count']} | {r['calibration_count']} | {'/'.join(str(x) for x in r['source_success'].values())} |")
    lines+=['', 'VGG19 主划分自动降低 G 的相对系数，而 ViT 自动提高；这与先前在 15° 测试缓存上观察到的有利方向相反。这个结果是在锁定权重后才看到的，未据此改训练目标、参数或源攻击。', '',
        '## 九种开发划分是否稳定', '',
        '这是三种种子×三折对同一开发池的重复划分，不是九次独立分类器训练。测试集保持同一批。检出率增益单位为百分点。', '',
        '| 分类器 | 自动低误报相对原版：均值 | 最小～最大 | 正增益次数 | 原始 G 系数最小～最大 |', '|---|---:|---:|---:|---|']
    for model in options['models']:
        base=float(result(model,'csrd')['tpr'])
        selected=[r for r in rows if r['model']==model and r['protocol']==options['primary_protocol'] and r['method']=='auto_low_fpr']
        gains=[100*(float(r['tpr'])-base) for r in selected]
        ws=[r for r in locks if r['model']==model and r['protocol']==options['primary_protocol'] and r['method']=='auto_low_fpr']
        ratios=[r['raw_coefficient_G']/r['raw_coefficient_I'] if r['raw_coefficient_I'] else np.inf for r in ws]
        lines.append(f"| {MODELS[model]} | {np.mean(gains):+.2f} | {min(gains):+.2f}～{max(gains):+.2f} | {sum(g>0 for g in gains)}/9 | {min(ratios):.3f}～{max(ratios):.3f} |")
    lines+=['', '## 源数据内部的留出场景表现', '',
        '下面只看主划分的 17° 开发源 PGD，两预算等权。拟合组是训练内诊断，校准组攻击图没有参与学习权重；校准组 ROC 仍按其自身正常图计算，只用来诊断迁移，不用于再选择方案。正常样本数量小，每侧的可实现 5% 预算会略低于 5%。', '',
        '| 分类器 | 拟合场景：原版／自动 | 留出场景：原版／自动 |', '|---|---:|---:|']
    for model in options['models']:
        cells=[]
        for role in ('fit','calibration'):
            vals=[]
            for method in ('csrd','auto_low_fpr'):
                selected=[r for r in source if r['model']==model and r['role']==role and r['method']==method
                          and r['seed']==options['split_seeds'][0] and r['fold']==options['primary_fold']]
                vals.append(np.mean([r['n_hit']/r['n_success'] for r in selected]))
            cells.append('/'.join(f'{v:.2%}' for v in vals))
        lines.append('| '+' | '.join([MODELS[model],*cells])+' |')
    lines+=['', '源数据中代理损失下降不等于源留出检出率一定提高，更不等于跨俯角、跨攻击后仍提高。不能只用训练损失说明方法有效，也不能把全部退步直接归因于某一种网络结构。', '',
        '## 未参与学习的 AutoAttack', '',
        '| 分类器 | 原版 PGD 均值 | 自动 PGD 均值 | 原版 AutoAttack 均值 | 自动 AutoAttack 均值 |', '|---|---:|---:|---:|---:|']
    for model in options['models']:
        cells=[]
        for family in ('pgd','autoattack'):
            for method in ('csrd','auto_low_fpr'):
                selected=[r for r in metrics if r['model']==model and r['method']==method and primary(r) and r['condition'].startswith(family+'_')]
                cells.append(f"{np.mean([float(r['matched_hits'])/int(r['n_success']) for r in selected]):.2%}")
        lines.append('| '+' | '.join([MODELS[model],*cells])+' |')
    lines+=['', '## 攻击预算迁移对照', '',
        '以下只改变允许拟合权重的开发 PGD 预算，其余规则相同。主协议仍为两预算，不能按本表挑测试最优源协议。每格是全部四条件的平均检出率。', '',
        '| 分类器 | PGD4 开发 | PGD8 开发 | 两预算开发（主） |', '|---|---:|---:|---:|']
    for model in options['models']:
        vals=[]
        for protocol in ('pgd4_only','pgd8_only','mixed_pgd'):
            r=next(r for r in rows if r['model']==model and r['method']=='auto_low_fpr' and r['protocol']==protocol
                   and int(r['seed'])==options['split_seeds'][0] and int(r['fold'])==options['primary_fold'])
            vals.append(f"{float(r['tpr']):.2%}")
        lines.append('| '+' | '.join([MODELS[model],*vals])+' |')
    lines+=['', '## 17° 独立正常阈值迁移后的实际误报', '',
        '每格为实际正常误报率／成功攻击检出率。此表不能与恰好约 5% 误报的 ROC 表混用。', '',
        '| 分类器 | 原版 | 固定尾分数求和 | 自动低误报 | 自动全 AUC |', '|---|---:|---:|---:|---:|']
    for model in options['models']:
        lines.append('| '+' | '.join([MODELS[model],*[f"{float(result(model,m)['frozen_fpr']):.2%}／{float(result(model,m)['frozen_tpr']):.2%}"
                                                    for m in ('csrd','tail_sum','auto_low_fpr','auto_full_auc')]])+' |')
    lines+=['', '## 配对增益区间', '',
        '主权重固定后，按官方测试 ParentScene 重抽 2000 次。区间不包含重新拟合权重、重训分类器等不确定性，也未作多重比较校正。', '',
        '| 分类器 | 自动低误报相对原版：百分点 [95% 区间] |', '|---|---:|']
    for model in options['models']:
        r=next(r for r in pairs if r['model']==model and r['method']=='auto_low_fpr' and r['baseline']=='csrd')
        lines.append(f"| {MODELS[model]} | {100*float(r['gain']):+.2f} [{100*float(r['low']):+.2f}, {100*float(r['high']):+.2f}] |")
    lines+=['', '## 逐攻击条件', '']
    for model in options['models']:
        lines += [f'### {MODELS[model]}','','| 条件 | 成功数/全部数 | 原版 AUROC/检出率 | 自动低误报 AUROC/检出率 | 自动全 AUC AUROC/检出率 |',
                  '|---|---:|---:|---:|---:|']
        for c in options['conditions']:
            selected=[next(r for r in metrics if r['model']==model and r['method']==m and r['condition']==c and primary(r))
                      for m in ('csrd','auto_low_fpr','auto_full_auc')]
            lines.append('| '+' | '.join([c,f"{selected[0]['n_success']}/{selected[0]['n_all']}",
                  *[f"{float(r['auroc']):.4f}/{float(r['matched_hits'])/int(r['n_success']):.2%}" for r in selected]])+' |')
        lines+=['']
    rel='../../../'+output.relative_to(resolve_path('.')).as_posix()
    lines += ['## 结论', '',
        '1. 自动权重有明确的开发目标，且实际学出了不同分类器的不同系数；本轮权重和阈值没有使用官方测试样本拟合。',
        '2. 预定主划分上，低误报自动权重在五个分类器均低于原版，不能作为已验证的通用升级。VGG19 在九个开发划分的平均增益为正，但存在负增益且权重不稳定；不能挑一折写成确定提升。',
        '3. 全 AUC 风险对照也未解决问题。少量源攻击、源正常高分图及俯角变化会影响权重学习，当前证据不能保证开发分量偏好能迁移。训练目标正确不等于有限样本下得到的权重可靠。',
        '4. 独立 17° 阈值在 15° 的实际误报明显偏离 5%。本轮没有借用测试正常图修正它，因而 ROC 表不能被描述为真实部署效果。',
        '5. 不根据本轮测试表再选择超参数、源预算或模型专用权重。保留原版作为通用基线，自动权重当前作为失败/不稳定的探索结果归档。', '',
        f'[锁定权重和阈值]({rel}/weights_locked.json) · [逐条件计数]({rel}/metrics.csv) · [所有划分汇总]({rel}/summary.csv) · '
        f'[源场景留出诊断]({rel}/source_diagnostics.csv) · [配对区间]({rel}/paired.csv) · [复核]({rel}/verification.json)']
    destination=resolve_path('docs/studies/csrd_anchor_improvements/自动IG权重实验结果.md')
    destination.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    assert sha256_file(lockfile)==before
    save_json(output/'report.json',dict(document=str(destination.relative_to(resolve_path('.'))),weights_unchanged=True))
    print(destination,flush=True)


if __name__=='__main__':main()
