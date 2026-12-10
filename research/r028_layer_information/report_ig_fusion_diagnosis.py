"""Build a traceable Chinese explanation of IG fusion sample turnover."""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from ig_fusion import MODELS, load_config, resolve_path, save_json, write_rows
from ig_fusion_diagnosis import read_json, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    output = resolve_path(parser.parse_args().run)
    options = load_config(output / 'config.yaml')['ig_diagnosis']
    assert read_json(output / 'verification.json')['status'] == 'passed'
    fusion = resolve_path(options['fusion_run'])
    prior = [r for r in read_rows(fusion/'by_model.csv') if int(r['seed']) == options['seed']]
    groups = read_rows(output/'groups.csv')
    conditions = read_rows(output/'by_condition_group.csv')
    scaling = read_rows(output/'scaling.csv')
    normals = read_rows(output/'normal_samples.csv')
    records = read_rows(output/'samples.csv')
    controls = read_rows(output/'controls.csv')
    examples = read_rows(output/'examples.csv')
    categories = read_rows(output/'by_class_group.csv')
    def group(model, key):
        return next(r for r in groups if r['model']==model and r['method']=='tail_sum' and r['group']==key)
    def old(model, method):
        return next(r for r in prior if r['model']==model and r['method']==method)
    control_summary = []
    for model in options['models']:
        for method in options['controls']:
            rows = [r for r in controls if r['model']==model and r['method']==method]
            by_condition = defaultdict(list)
            for r in rows:
                by_condition[r['condition']].append(r)
            tprs = [sum(float(r['n_hit']) for r in rs)/sum(int(r['n_success']) for r in rs) for rs in by_condition.values()]
            control_summary.append(dict(model=model, method=method, tpr=float(np.mean(tprs)),
                agreement=sum(int(r['agreement_with_full']) for r in rows)/sum(int(r['n_success']) for r in rows),
                control_only_hits=sum(float(r['control_only_hits']) for r in rows),
                full_only_hits=sum(float(r['full_only_hits']) for r in rows)))
    write_rows(output/'control_summary.csv', control_summary)
    rel = '../../../'+output.relative_to(resolve_path('.')).as_posix()
    lines = ['# 为什么 I、G 校准求和帮助 VGG19，却损害 ViT', '',
        '本轮逐图追踪上一轮的固定分数，重点解释连续尾分数求和。没有重新训练、重新攻击、调参或挑选新方案。主划分种子 5721，五项正常分布映射与阈值检查均沿用上轮。按场景分折，所有比较匹配 120/2425≈4.95% 的正常误报预算。', '',
        '**直接发现：正常分布校准明显提高了 G 相对 I 的权重。VGG19 中被补救的主要是 G 明显异常、I 不够异常的攻击图；ViT 中被牺牲的主要是 I 异常、G 却较普通的攻击图。两类样本数量不同，因此净效果相反。**', '',
        '[诊断清单](IG融合样本诊断清单.md) · [上一轮结果](IG分解校准组合结果.md)', '',
        '## 先看哪些样本改变了决定', '',
        '| 分类器 | 原版检出率 | 校准求和检出率 | 新增检出输出 | 丢失检出输出 | 新增组涉及原图数 | 丢失组涉及原图数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in options['models']:
        gain, loss = group(model,'gained'), group(model,'lost')
        lines.append(f"| {MODELS[model]} | {float(old(model,'csrd')['tpr']):.2%} | {float(old(model,'tail_sum')['tpr']):.2%} | {gain['count']} | {loss['count']} | {gain['unique_originals']} | {loss['unique_originals']} |")
    lines += ['', '输出计数汇总 PGD/AutoAttack × 4/255、8/255，同一原图可产生四个输出。涉及原图数在各组内部去重；同一原图可能在不同攻击条件下同时进入新增组和丢失组，不能将两组去重数相加。检出率先按条件计算再等权平均，不能简单用总净增加数除以 2425。', '',
        '| 分类器 | 攻击条件 | 新增检出 | 丢失检出 | 净增加 |', '|---|---|---:|---:|---:|']
    for model in options['models']:
        for condition in ('pgd_4_255','pgd_8_255','autoattack_4_255','autoattack_8_255'):
            counts = {r['group']:int(r['count']) for r in conditions if r['model']==model and r['condition']==condition and r['method']=='tail_sum'}
            g,l = counts.get('gained',0),counts.get('lost',0)
            lines.append(f'| {MODELS[model]} | {condition} | {g} | {l} | {g-l:+d} |')
    lines += ['', 'VGG19 的新增检出中，681/781（87.20%）来自 4/255 两个条件。ViT 在四个条件均净丢失，退步并非单个攻击条件造成。', '',
        '## 新增和丢失图的 I、G 有什么区别', '',
        '百分位按每张图所属折的正常分布拟合集计算。97% 表示其分数高于拟合集约 97% 的正常图。下面是组内中位数，不是把同一张图的各列拼出来。', '',
        '| 分类器 | 样本组 | 输出数 | I 百分位中位数 | G 百分位中位数 | I 单独能检出 | G 单独能检出 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for model in options['models']:
        for key,label in [('gained','新增检出'),('lost','丢失检出')]:
            r=group(model,key)
            lines.append(f"| {MODELS[model]} | {label} | {r['count']} | {float(r['I_percentile_median']):.2%} | {float(r['G_percentile_median']):.2%} | {float(r['I_detected']):.0f} | {float(r['G_detected']):.0f} |")
    lines += ['',
        'VGG19 新增组的 G 已很少见，但 I 的异常程度不够。781 个新增输出中 730 个（93.47%）用 G 单独能检出，I 单独一个也检不出。它原来就有 G 这条线索，融合改变了它在总分中的分量。VGG19 也付出代价：丢失的 107 个输出中，102 个原本可由 I 单独检出。', '',
        'ViT 丢失组则相反：I 的中位百分位为 97.13%，G 只有 66.25%。742 个丢失输出中 716 个（96.50%）用 I 单独能检出，G 单独一个也检不出。ViT 确实也补回 305 个输出，其中 264 个用 G 单独能检出，但数量不足以抵消丢失。不能说 G 在 ViT 上完全无效。', '',
        '这里 I 单独、G 单独也分别使用相同正常误报预算，因此不是拿更宽松的单项阈值解释融合结果。', '',
        '## 校准究竟改变了什么', '',
        '在 I、G 都超过各自正常 95% 分位点时，本轮连续尾分数求和严格写成：', '',
        r'\[T(x)=a_I I(x)+a_G G(x)+b.\]', '',
        r'对同一折，除去正比例因子与常数，排序等价于 \(I+(a_G/a_I)G\)。原版是 \(I+G\)。这说明尾部校准同时做了分量重加权。低于分位点的区间则保留分段非线性，不能对全部样本直接套用上式。', '',
        '| 分类器 | 折 0 的 G 相对权重 | 折 1 | 折 2 |', '|---|---:|---:|---:|']
    for model in options['models']:
        rows=[r for r in scaling if r['model']==model]
        lines.append('| '+' | '.join([MODELS[model],*[f"{float(r['G_relative_weight']):.2f}" for r in rows]])+' |')
    lines += ['',
        '两种网络都把 G 的相对权重明显提高了。正常 G 的 80%–95% 分位跨度比 I 窄，因此同样增加 0.01 的原始分数，G 会得到更大的校准增量。但是，正常分数集中并不能证明它对攻击更有判别力。上一轮相同误报率下，VGG19 的 G 单独检出率为 74.09%，I 为 64.29%；ViT 的 G 只有 33.01%，I 为 59.58%。', '',
        '为区分线性重加权与校准非线性的影响，使用正常拟合得到的斜率，预定三个事后机制诊断对照，均重新匹配相同正常误报预算。它们不使用攻击标签拟合，也不当成独立验证的新方法。', '',
        '| 分类器 | 原版 | 只按尾斜率线性重加权 | 仅 I 保留非线性 | 仅 G 保留非线性 | 完整校准求和 | 线性对照与完整方案报警一致率 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model in options['models']:
        values=[next(r for r in control_summary if r['model']==model and r['method']==method) for method in options['controls']]
        lines.append('| '+' | '.join([MODELS[model],f"{float(old(model,'csrd')['tpr']):.2%}",
            *[f"{r['tpr']:.2%}" for r in values], f"{float(old(model,'tail_sum')['tpr']):.2%}",f"{values[0]['agreement']:.2%}"])+ ' |')
    lines += ['',
        '只做线性重加权已经重现主要提升/退步方向，且与完整方案在全部成功攻击输出上的报警决定超过 99% 一致。因此，本轮差异主要可由 I/G 相对权重变化解释。非线性有剩余影响，但没有证据把主要收益归结为一种更复杂的新机制。', '',
        '## 具体样本怎么算', '',
        '以下均为 AutoAttack 4/255。每组选择分数裕量变化最接近该组中位数的实例，不是专挑最夸张的图。阈值属于各自场景折，不能跨折混用。', '',
        '| 分类器/变化 | 文件与错分类 | I | G | I 正常百分位 | G 正常百分位 | 原版分数/阈值 | 校准后分数/阈值 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in examples:
        if r['example_kind']!='median_change':continue
        label='新增' if r['group']=='gained' else '丢失'
        lines.append(f"| {MODELS[r['model']]}／{label} | {r['path']}，{r['true_class']}→{r['predicted_class']} | {float(r['I']):.4f} | {float(r['G']):.4f} | {float(r['I_percentile']):.2%} | {float(r['G_percentile']):.2%} | {float(r['old_score']):.4f}/{float(r['old_threshold']):.4f} | {float(r['new_score']):.4f}/{float(r['new_threshold']):.4f} |")
    lines += ['',
        'VGG19 新增的 D7 图 HB15080：原图 I=0.4386、G=0.1048，攻击后变成 I=0.5316、G=0.2315。G 已到正常 97.21% 分位，但原始相加只有 0.7631，低于原版报警线 1.0538。校准后 I 项为 1.3527、G 项为 4.0374，合计 5.3901，超过新报警线 5.2253。它被补回是因为 G 的异常性在新总分中占了更大分量。', '',
        'ViT 丢失的 BTR70 图 HB04938：原图 I=0.6837、G=0.1259，攻击后 I 上升到 0.8114，G 却下降到 0.0974。I 达到正常 97.13% 分位，G 只有 70.16%。原版 0.9088 超过报警线 0.8565；校准后 I 项为 3.4713、G 项为 1.2080，合计 4.6793，低于新报警线 5.4449。I 这条线索仍在，但改变组合和正常阈值后，这张图不再报警。新旧分数单位不同，不能直接用 4.6793 比 0.9088 大来判断更异常。', '',
        '正常图按原预测类别评分，攻击图按攻击后预测类别评分；两者参考类别可能不同。这些变化描述的是完整检测器响应，不能解释为固定同一参考类别下的纯特征变化。', '',
        f'![正常图、攻击图与扰动差值]({rel}/sample_pairs.png)', '',
        '图中每行依次是正常图、攻击图、差值。差值按固定 ±4/255 的色标显示。每组同时保存中位变化和最大变化实例，整体结论依据全量样本统计，不能靠肉眼区分这些图。', '',
        '## 报警边界怎样移动', '',
        f'![I-G 平面的报警边界]({rel}/decision_boundaries.png)', '',
        '图只展示 AutoAttack 4/255 的折 0，使用该折自己的阈值；不混合不同折的分数。横轴 I、纵轴 G，黑虚线为原版，紫线为校准求和。橙点是新增检出，红点是丢失检出，蓝点是共同检出，灰点包含正常图和共同漏检的攻击图。绘图窗口截取至分数 99% 分位附近以便观察，统计没有截断样本。', '',
        '边界向“G 高、I 较低”的区域扩展，同时收回一部分“I 高、G 较低”的区域。VGG19 的橙点更多，ViT 的红点更多。这种边界移动是计算结果，不是仅凭网络结构推测。', '',
        '## 正常误报有没有偷偷变多', '',
        '| 分类器 | 原版正常误报数 | 融合正常误报数 | 两者共同误报 | 融合新增误报 | 融合移除误报 |', '|---|---:|---:|---:|---:|---:|']
    for model in options['models']:
        rs=[r for r in normals if r['model']==model and r['method']=='tail_sum']
        counts={g:sum(r['group']==g for r in rs) for g in ('both_hit','gained','lost')}
        lines.append(f"| {MODELS[model]} | {sum(float(r['old_hit']) for r in rs):.0f} | {sum(float(r['new_hit']) for r in rs):.0f} | {counts['both_hit']} | {counts['gained']} | {counts['lost']} |")
    lines += ['', '此表是正常评价图上的 ROC 预算匹配。独立正常校准阈值的实际误报并不恰好相同，上一轮报告已单列。本轮机制解释没有把增加正常误报当成检测收益。', '',
        '## 是否集中在某一类目标', '',
        '| 真实类别 | VGG19 新增 | VGG19 丢失 | ViT 新增 | ViT 丢失 |', '|---|---:|---:|---:|---:|']
    for category in ('2S1','BMP2','BRDM2','BTR60','BTR70','D7','T62','T72','ZIL131','ZSU234'):
        values=[]
        for model in options['models']:
            for key in ('gained','lost'):
                values.append(sum(int(r['count']) for r in categories if r['model']==model and r['method']=='tail_sum'
                                  and r['true_class']==category and r['group']==key))
        lines.append('| '+' | '.join([category,*map(str,values)])+' |')
    lines += ['', '新增和丢失都跨多个类别，不能把差异归结为一个展示样本或单一类别。这仍是固定模型、固定特征表示和参考库上的现象，不能推广为“CNN 的 G 一定有效、Transformer 的 G 一定无效”。', '',
        '## 结论及边界', '',
        '1. VGG19 的主要收益来自提高已有 G 线索的权重；781 个新增输出中，绝大多数已可由 G 单独检出。融合对 G 单独的额外增益只有上一轮报告的约 0.98 个百分点。',
        '2. ViT 退步来自丢掉更多 I 明显异常而 G 普通的攻击图。相同的正常分布校准并不会知道哪个分量对攻击更可靠。',
        '3. 本轮足以解释评分和阈值如何造成差异，尚不足以解释为何某种网络表示更容易让 G 异常。回答后一问题需控制层、特征压缩与参考库等因素，不能直接用 CNN/Transformer 名称作原因。',
        '4. 不据此按测试结果为各骨干手选融合权重。线性重加权对照是本轮诊断，不宣称为新的独立有效方法；本轮也没有新增自适应攻击评价。', '',
        f'[逐图记录]({rel}/samples.csv) · [新增丢失分组]({rel}/groups.csv) · '
        f'[诊断对照]({rel}/control_summary.csv) · [具体例图数值]({rel}/examples.csv) · [复核]({rel}/verification.json)']
    destination=resolve_path('docs/studies/csrd_anchor_improvements/IG融合增减样本与机制诊断.md')
    destination.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    save_json(output/'report.json',dict(document=str(destination.relative_to(resolve_path('.'))), status='complete'))
    print(destination,flush=True)


if __name__=='__main__':
    main()
