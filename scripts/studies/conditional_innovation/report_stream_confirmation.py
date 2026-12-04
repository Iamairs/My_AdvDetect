"""汇总已完成且独立审计的强攻击确认；范围和额外资源随表格一起报告。"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import save_json,sha256_file


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml');cfg=config['stream_confirmation']
    if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Run not complete')
    audit=json.loads((source/'independent_audit.json').read_text(encoding='utf-8'))
    if any(v['verified']!=v['recorded'] for v in audit['methods'].values()):raise ValueError('Witness audit incomplete')
    if sha256_file(source/'common_pool.pt')!=audit['source_pool_sha256']:raise ValueError('Audited pool changed')
    if json.loads((Path(audit['directory'])/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Audit job not complete')
    attack=json.loads((source/'adaptive_metrics.json').read_text(encoding='utf-8'));paired=json.loads((source/'paired_comparisons.json').read_text(encoding='utf-8'))
    primary=cfg['primary_mode'];n=attack['n'];name_map={'classifier':'原分类器','lr':'完整LR','anchor_margin':'原鲁棒参照间隔','predicted_margin':'正常拟合的参照预测头间隔','simple_confidence_max':'参照预测头＋弱模型范数组合'}
    independent=cfg['phase']=='independent_confirmation64'
    lines=['# 冻结工程参考候选的强攻击验证','',
        '这是公开鲁棒骨干加正常拟合预测头及输出幅度组合的工程验证。用户已确认允许工程组合，以优于完整LR并通过自适应验证为当前目标；已有鲁棒预训练收益仍如实归因。','',
        '评分依据：主模型当前预测类别在独立预测头上的负类别间隔，与主模型logit范数上异常按正常训练尺度标准化取max。全部主分类仍由原ResNet18输出；检测分数高于正常校准阈值时拒绝。','',
        f'本次范围：{cfg["phase"]}，{n}张原本正确原图；L∞=8/255、输入[0,1]。普通PGD/标准AutoAttack与检测器联合PGD/APGD/Square的威胁模型分别报告。','']
    if independent:
        from scripts.methods.reference_confidence.plot import plot_confirmed
        plot_confirmed(source)
        ordinary=json.loads((source/'ordinary_metrics.json').read_text(encoding='utf-8'))
        aa=json.loads((source/'ordinary_autoattack_metrics.json').read_text(encoding='utf-8')) if (source/'ordinary_autoattack_metrics.json').is_file() else {}
        lines += ['正常校准test[2000:3000]；正常评价及普通PGD为test[3000:4000]；从后者原本正确图按固定种子抽64图，额外运行标准AutoAttack和检测器联合搜索。方法在读取这些分数前已冻结。','',
            f'| 方法 | 正常误报（95%区间） | 普通PGD漏过 | PGD AUROC | 标准AA漏过（{n}图） | 联合已核验绕过 |',
            '|---|---:|---:|---:|---:|---:|']
        for name in cfg['modes']:
            normal=ordinary[name]['clean_fpr']*100;pgd=ordinary[name]['joint_success_rate_on_clean_correct']*100
            aa_value=f"{aa[name]['joint_success_rate_on_clean_correct']*100:.2f}%" if name in aa else '未执行'
            normal_ci=audit['normal']['evaluation'][name]['fpr_interval95']
            auc=ordinary[name]['auroc_all_generated']*100
            lines.append(f"| {name_map.get(name,name)} | {normal:.2f}% [{normal_ci[0]*100:.2f}, {normal_ci[1]*100:.2f}] | {pgd:.2f}% | {auc:.2f}% | {aa_value} | {attack['methods'][name]['verified']}/{n} |")
        lines+=['','所有阈值使用同一正常校准集和名义5%误报目标；实际评价误报并不相等，应连同漏过结果一起比较。PGD AUROC使用全部1000正常/生成图；普通PGD漏过以主分类器原本正确图为分母。']
        data=torch.load(source/'normal_data.pt',map_location='cpu',weights_only=False)  # Own audited NumPy archive.
        thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
        normal_hits={name:data['clean']['scores'][name]>thresholds[name]['threshold'] for name in cfg['modes']}
        differences=normal_hits[primary].astype(float)-normal_hits['lr'].astype(float)
        rng=np.random.default_rng(20261043);boot=[]
        for start in range(0,5000,250):
            rows=rng.integers(len(differences),size=(250,len(differences)));boot.extend(differences[rows].mean(1).tolist())
        clean_paired={'method_minus_lr_fpr':float(differences.mean()),'interval95':np.quantile(boot,[.025,.975]).tolist(),
            'method_only_rejected':int((normal_hits[primary]&~normal_hits['lr']).sum()),
            'lr_only_rejected':int((normal_hits['lr']&~normal_hits[primary]).sum()),
            'both_rejected':int((normal_hits['lr']&normal_hits[primary]).sum()),'n':len(differences),
            'scope':'descriptive paired normal-image bootstrap,5000 repetitions; no threshold or method is changed'}
        save_json(source/'normal_paired_comparison.json',clean_paired)
        ci=clean_paired['interval95']
        lines+=['',f"正常误报的逐图配对差（组合减LR）：{clean_paired['method_minus_lr_fpr']*100:.2f}个百分点，95%描述性bootstrap区间[{ci[0]*100:.2f}, {ci[1]*100:.2f}]个百分点。这是误报代价，不能与攻击漏过改善相混。"]
        lines+=['','![冻结工程组合独立确认](figures/engineering_confirmation.png)']
    else:
        lines += ['这是已反复参与方法开发的16图，不能当作最终留出证据。','',
            '| 方法 | 全部累计候选的已核验绕过 |','|---|---:|']
        for name in cfg['modes']:lines.append(f"| {name_map.get(name,name)} | {attack['methods'][name]['verified']}/{n} |")
    lines+=['','漏过指原本分类正确的图被攻击后误分类且检测仍接受，越低越好。正常误报包括原分类器自身会误分类的正常图，未用真实标签帮助部署检测。','',
        '## 实际搜索与独立重载','',
        f"联合PGD：最多{cfg['pgd']['targets']}错误目标、{cfg['pgd']['steps']}步、{cfg['pgd']['restarts']}次重启、损失权重{cfg['pgd']['lambdas']}。",'',
        f"联合APGD：每目标最多{cfg['apgd']['steps']}步、{cfg['apgd']['restarts']}次重启、分类尺度{cfg['apgd']['classifier_scales']}；使用自定义联合代理，不称标准AutoAttack。",'',
        f"无梯度Square：每个剩余图最多{cfg['square']['queries']}目标函数查询，每次计算全部错误类条件分数；属于使用白盒公式但不求输入梯度的搜索，不称纯黑盒。普通标准AA由原库的standard配置运行。",'',
        '每个候选都在真实argmax下验收；已存在有效见证的方法/图像对可跳过后续评分，二元成功并集不变。只保留有效见证、原始批次上下文与事件，未保存全部图像轨迹。优化目标有微小内部接受裕量，但成功判定始终使用原阈值。','']
    for name,value in audit['methods'].items():
        ci=value['observed_joint_success_interval95'];lines.append(f"- {name_map.get(name,name)}：原捕获上下文{value['verified']}/{n}通过，单图重放{value['verified_as_single_image']}/{n}通过；联合比例的二项区间[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]。")
    lines+=['','区间描述当前样本和已执行攻击预算；没有找到绕过的样本不构成鲁棒证书。配对bootstrap主比较在实验前固定，其他比较为探索性，未作多重比较校正。','',
        '## 逐图配对比较','', '```json',json.dumps(paired,ensure_ascii=False,indent=2),'```','',
        '## 额外资源与限制','',
        '独立骨干是公开Sehwag2021Proxy_R18，使用已有对抗训练及1000万合成图训练。正常预测头仅用本项目8000正常训练行拟合；原弱分类器和完整LR不重训。比较的像素预算、原图、正常阈值数据完全相同，但训练资源不相同，不能据此宣称检测机制以同等资源胜过LR。','',
        '原弱分类器来自用户既有检查点，其原始训练身份记录不完整；本次绑定了检查点、数据、代码及正常拟合切分。结论局限于该CIFAR-10/ResNet18资产和已执行威胁模型，未覆盖CIFAR-100、其他骨干或多种子。','']
    if (source/'costs.json').is_file():
        costs=json.loads((source/'costs.json').read_text(encoding='utf-8'))
        lines+=['## 同机评分成本','','输入传输不计、10次预热40次重复；以下是实际研究代码的评分耗时。','','| 方法 | batch1 毫秒/图 | batch16 毫秒/图 |','|---|---:|---:|']
        cases=['classifier',*cfg['modes']]
        if 'deployed_reference_confidence/batch1' in costs['costs']:
            cases.append('deployed_reference_confidence');name_map['deployed_reference_confidence']='组合独立部署版'
        for name in cases:
            a=costs['costs'][f'{name}/batch1']['mean_ms_image'];b=costs['costs'][f'{name}/batch16']['mean_ms_image']
            lines.append(f'| {name_map.get(name,name)} | {a:.3f} | {b:.3f} |')
        lines+=['','拟合缓冲区与模型参数的字节数：','','```json',json.dumps(costs['bytes'],ensure_ascii=False,indent=2),'```']
    else:lines+=['成本尚未在本候选上独立测量；不能用另一算法的耗时代替。']
    if (source/'deployment_parity.json').is_file():
        from scripts.methods.reference_confidence.analyze import analyze_confirmed
        mechanism=analyze_confirmed(source)
        exported=json.loads((source/'deployment_parity.json').read_text(encoding='utf-8'))
        lines+=['','## 独立部署导出','',f"已比较{exported['images_compared']}行真实分数并重放主候选捕获上下文，最大差{exported['maximum_score_difference']}；两次真实输入梯度最大差{exported['input_gradient_max_differences']}。独立推理不加载LR、残差或研究缓存。",'',
            f"导出检查点：`{exported['checkpoint']}`；使用`python scripts/methods/reference_confidence/predict.py --input <原始图像张量.pt> --output <结果.pt>`。"]
        if 'gradient_validation_mode' in exported:
            lines+=['','前向对等检查使用原后端设置；导数对等检查临时使用CuDNN确定性诊断模式，完成后恢复原设置。默认GPU反向重复计算本身存在约1e-5相对L2波动；受控GPU和CPU float64下新旧导数相同。首次失败日志及`export_gradient_diagnostic.json`保留；模型、阈值和原攻击不变。']
        counts=mechanism['categories'];total=mechanism['retained_successes_analyzed']
        lines+=['','## 保留成功见证的机制检查','',
            f"对{total}个已核验保留见证重新使用独立部署版评分：{mechanism['reference_head_still_correct']}个参照预测头仍正确，{mechanism['original_reference_still_correct']}个原公开参照头仍正确。",'',
            f"互斥情形：参照头与弱模型仍不一致但被软阈值接受{counts['accepted_disagreement']}个；参照头从原图正确转为与错误预测一致{counts['reference_head_migrated_from_correct']}个；原图参照头本来已不正确、攻击后与错误预测一致{counts['reference_head_was_already_incorrect_and_now_agrees']}个。",'',
            '这是保留见证的描述，不是全部轨迹，也不能将所有成功归因于同一种机制。具体逐图分量和原始间隔统计见`witness_mechanism_analysis.json`。']
    if (source/'matched_lr_sensitivity_link.json').is_file():
        from scripts.methods.reference_confidence.analyze import analyze_confirmed
        extra=json.loads((source/'matched_lr_sensitivity_link.json').read_text(encoding='utf-8'))
        extra_source=resolve_path(extra['run']);extra_audit=json.loads((extra_source/'independent_audit.json').read_text(encoding='utf-8'))
        if sha256_file(extra_source/'common_pool.pt')!=extra_audit['source_pool_sha256']:raise ValueError('Matched sensitivity pool changed')
        if json.loads((Path(extra_audit['directory'])/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Matched sensitivity audit not complete')
        extra_mechanism=analyze_confirmed(extra_source)
        provenance=json.loads((extra_source/'threshold_provenance.json').read_text(encoding='utf-8'))
        extra_pool=torch.load(extra_source/'common_pool.pt',weights_only=False,map_location='cpu')
        additional_events=extra_pool['events'][provenance['inherited_event_count']:]
        lines+=['','## 追加：实际误报对齐的LR敏感性检查','',
            f"把LR阈值事后调到同一1000正常图的组合实际误报{extra['both_observed_normal_fpr']*100:.2f}%，并给LR额外完整联合搜索预算；组合分数和阈值未变。新候选共同验收后，LR {extra['matched_lr_verified']}/{extra['n']}、组合 {extra['primary_verified']}/{extra['n']}被绕过。",'',
            f"实际执行：旧LR自身见证{provenance['lr_valid_source_witnesses_at_new_threshold']}/64仍有效，重放其他保留种子后{provenance['lr_successes_after_retained_seed_replay']}/64；随后{len(additional_events)}个追加PGD批次补齐。LR已全部绕过，按真实成功提前结束，未执行预留APGD/Square。",'',
            '这是对LR有利的事后操作点检查，不能替代独立正常校准。前面表格/图片是原定预算；本节是加入额外搜索后的更强候选并集，最终经验抵抗判断采用后者。','',
            '逐图配对比较（LR减组合）：','','```json',json.dumps(extra['paired_lr_minus_primary'],ensure_ascii=False,indent=2),'```','',
            f"追加并集的{extra_mechanism['retained_successes_analyzed']}个组合见证中，{extra_mechanism['reference_head_still_correct']}个拟合参照头仍正确，{extra_mechanism['original_reference_still_correct']}个原参照仍正确。完整报告：`{extra['report']}`。"]
    (source/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    status={'source':str(source),'phase':cfg['phase'],'primary_mode':primary,'independent':independent,
        'primary_joint_success':attack['methods'][primary]['success'],'lr_joint_success':attack['methods']['lr']['success'],
        'n':n,'audit_complete':True,'cost_complete':(source/'costs.json').is_file(),
        'objective_completion':'must be assessed against actual metric/FPR evidence and user constraints; this report does not mark the goal complete'}
    save_json(source/'report_status.json',status);print(str(source/'report.md'))


if __name__=='__main__':main()
