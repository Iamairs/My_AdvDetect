"""A concise report from completed, independently replayed measured results."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import resolve_path, load_config
from advdetect.datasets.mstar import validate_mstar_dataset
from research.r015_sar_benchmark.reporting import ORDER,COLORS,write_table,setup,savefig,fmt


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mean_sd(row,field,percentage=False):
    mean=row.get(field+'_mean');sd=row.get(field+'_std')
    if mean is None:
        return '—'
    scale=100 if percentage else 1
    precision=2 if percentage else 4
    value=f'{mean*scale:.{precision}f}'
    if sd is not None:
        value+=f' ± {sd*scale:.{precision}f}'
    return value+('%' if percentage else '')


def build(suite,optimization=None,fusion_suite=None):
    children=read(suite/'children.json')
    if len(children)!=3 or any(c['status']!='complete' for c in children):
        raise RuntimeError('Finish all three declared seeds before publishing the summary')
    for child in children:
        config=load_config(resolve_path(child['directory'])/'config.yaml')
        validate_mstar_dataset(resolve_path(config['dataset']['root']))
        read(resolve_path(child['directory'])/'replay_audit.json')
    first=resolve_path(children[0]['directory'])
    first_standard=read(first/'standard_metrics.json')[0]
    first_adaptive=read(first/'adaptive_metrics.json')[0]
    seeds=[c['seed'] for c in children]
    provenance=read(suite/'suite_provenance_audit.json')
    if not provenance['critical_algorithm_sources_unchanged']:
        raise RuntimeError('Unresolved source provenance')
    aggregate=read(suite/'aggregate.json')
    def row(category,method,attack=None,calibration=None):
        matches=[r for r in aggregate if r['category']==category and r['method']==method
                 and r['attack_or_change']==attack and r['calibration']==calibration]
        if len(matches)!=1 or matches[0]['seeds_completed']!=3:
            raise ValueError((category,method,attack,calibration))
        return matches[0]
    attacks=['pgd_4px','autoattack_4px','pgd_8px','autoattack_8px','sraw']
    source=row('standard','CSRD','autoattack_8px','source_calibration')
    target=row('standard','CSRD','autoattack_8px','target_calibration')
    adaptive=next(r for r in aggregate if r['category']=='adaptive' and r['method']=='CSRD' and r['calibration']=='target_calibration')
    selections=[read(resolve_path(c['directory'])/'frozen_csrd_selection.json')['winner'] for c in children]
    lines=['# SAR对抗检测：结果与结论','',
           f'范围：MSTAR / ResNet18，三种子{seeds}。标准攻击与正常变化各{first_standard["n"]}张，自适应攻击为预先冻结的{first_adaptive["n"]}张（其中{first_adaptive["clean_correct_n"]}张原本分类正确）。三次沿用同一分类器和划分，重复检测拟合与攻击随机性；下表±为种子间标准差。',
           '', '## 已完成的实现', '',
           'PGD、完整standard AutoAttack与官方SRAW空间形变攻击；FS、LID、MD、既有LR、SAR能量检测ED及DoFA统一适配；原CSRD和八组层组合/空间池化消融；各自白盒自适应攻击、非恶意变化、计时/张量存储及失败样本诊断。净化不在本轮。',
           '', '## 标准攻击下的检测能力', '',
           '全体攻击输出AUROC。PGD/AutoAttack为Linf4/255和8/255；SRAW是不同的空间形变威胁，不能直接等同像素预算。成功攻击口径、TPR@FPR≤5%和固定阈值TPR见完整汇总。', '']
    lines.append(write_table(['方法','PGD4','AA4','PGD8','AA8','SRAW'],
                 [[name,*[mean_sd(row('standard',name,a,'target_calibration'),'auroc_all') for a in attacks]] for name in ORDER]))
    lines += ['', '原CSRD在正常分类正确样本与成功攻击上的补充指标：', '']
    lines.append(write_table(['攻击','AUROC成功口径','TPR@经验FPR≤5%','固定校准阈值TPR'],
                 [[a,mean_sd(row('standard','CSRD',a,'target_calibration'),'auroc_clean_correct_vs_successful'),
                   mean_sd(row('standard','CSRD',a,'target_calibration'),'tpr_at_empirical_fpr5_successful',True),
                   mean_sd(row('standard','CSRD',a,'target_calibration'),'tpr_successful',True)] for a in attacks]))
    lines += ['', '## 自适应攻击与层选择', '',
              '各方法针对自身分数及15°正常校准阈值分别攻击，联合绕过率是原本分类正确、攻击后分类错误且未被检测出的比例，越低越好。', '']
    ar=[r for r in aggregate if r['category']=='adaptive' and r['calibration']=='target_calibration']
    lines.append(write_table(['方法','联合绕过率','AUROC全部','成功攻击检出率'],
                 [[r['method'],mean_sd(r,'joint_bypass_clean_correct',True),mean_sd(r,'auroc_all'),mean_sd(r,'tpr_successful',True)] for r in ar]))
    lines += ['',f'开发集冻结的三次选择：{selections}。选择只依赖17°开发PGD，不依据15°结果重新挑选。原CSRD联合绕过率为{mean_sd(adaptive,"joint_bypass_clean_correct",True)}；标准攻击检测能力不能直接解释为自适应鲁棒性。',
              '', '## 正常变化与阈值迁移', '',
              f'原CSRD在15°正常评价集上，直接使用17°阈值的FPR为{mean_sd(source,"clean_fpr_all",True)}；用独立486张15°正常图校准后为{mean_sd(target,"clean_fpr_all",True)}。这两种部署条件分别报告，重新校准不改变AUROC。', '']
    changes=[r for r in aggregate if r['category']=='natural_change' and r['method']=='CSRD' and r['calibration']=='target_calibration']
    lines.append(write_table(['非恶意变化对照','CSRD误报率'],[[r['attack_or_change'],mean_sd(r,'fpr_all_normal',True)] for r in changes]))
    zero=next(r for r in read(first/'natural_change_metrics.json') if r['method']=='CSRD'
              and r['change']=='sraw_zero_displacement_resampling' and r['calibration']=='target_calibration')
    lines += ['', '斑点对照在已验证的Phoenix幅度平面施加额外统计乘性噪声后映射；位移、增益、高斯噪声及零位移TPS均为代理对照，不能宣称真实回波攻击或重新成像。',
              '', f'**SRAW解释限制：**官方实现的零位移TPS重采样本身就触发大量误报，主分类器准确率为{zero["classification_accuracy"]*100:.2f}%。因此SRAW的高检测AUROC包含对重采样变化的敏感性，不能单独据此证明识别出了恶意形变。保留官方实现与该对照，不根据评价结果修改变换。',
              '', '## 推理成本', '']
    costs={name:row('cost',name) for name in ORDER}
    lines.append(write_table(['方法','每图中位耗时均值 / ms','种子间标准差 / ms','额外常驻张量 / MiB'],
                 [[name,f'{costs[name]["median_ms_mean"]:.3f}',f'{costs[name]["median_ms_std"]:.3f}',
                   f'{costs[name]["extra_persistent_tensor_bytes_mean"]/2**20:.3f}'] for name in ORDER]))
    setup()
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.4,4.8))
    for name in ORDER:
        cost=costs[name];performance=row('standard',name,'autoattack_8px','target_calibration')
        ax.errorbar(cost['median_ms_mean'],performance['auroc_all_mean'],
                    xerr=cost['median_ms_std'],yerr=performance['auroc_all_std'],
                    fmt='*' if name.startswith('CSRD') else 'o',markersize=12 if name.startswith('CSRD') else 7,
                    color=COLORS[name],capsize=2,label=name)
    ax.set(xscale='log',xlabel='端到端耗时 / ms每图（batch=1）',ylabel='AUROC',title='MSTAR / ResNet18 · AutoAttack 8/255 · 三种子')
    ax.grid(alpha=.2);ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),fontsize=8)
    figures=suite/'figures';figures.mkdir(exist_ok=True)
    savefig(fig,figures/'aggregate_cost_auroc.png')
    lines += ['',f'![三种子成本与AUROC]({(figures/"aggregate_cost_auroc.png").as_posix()})',
              '', 'RTX3050 Laptop 4GB，batch=1，包含分类器、GPU同步与预热。同一批24张正常图重复计时；张量字节覆盖额外CPU/GPU常驻张量，排除共享主分类器与外部求解器内部工作区，不是峰值显存。',
              '', '## 鲁棒参照优化对照', '']
    if optimization is None:
        lines += ['CSRD_RA及同资源RA_Confidence尚未纳入本报告，不提前填写改进数据。']
    else:
        if read(optimization/'metadata.json')['status']!='complete':
            raise RuntimeError('Optimization not complete')
        read(optimization/'replay_audit.json')
        standard=read(optimization/'standard_metrics.json')
        attack=read(optimization/'adaptive_metrics.json')
        costs_opt=read(optimization/'cost_metrics.json')
        lines += ['以下是单次探索性优化：原分类器保持不变，增加一个只在17°训练/开发角色上对抗微调的参照编码器。RA_Confidence使用同样双网络但不使用QP，不能把增加模型的收益全部归因于共同参考拟合。', '']
        rows=[]
        for name in ['CSRD','RA_Confidence','CSRD_RA']:
            s=next(r for r in standard if r['method']==name and r['attack']=='autoattack_8px' and r['calibration']=='target_calibration')
            a=next(r for r in attack if r['method']==name and r['calibration']=='target_calibration')
            c=next(r for r in costs_opt if r['method']==name)
            rows.append([name,fmt(s['auroc_all']),fmt(a['joint_bypass_clean_correct'],True),fmt(s['clean_fpr_all'],True),f'{c["median_ms"]:.3f}'])
        lines.append(write_table(['方法','AA8 AUROC全部','自身自适应联合绕过率','正常FPR','耗时 / ms每图'],rows))
        lines += ['',f'优化完整报告：[{optimization.name}]({(optimization/"研究结果.md").as_posix()})。单次数据不冒充三次重复结果；是否值得继续优化，需同时看标准检测、联合绕过和额外成本。']
    if fusion_suite is not None:
        if read(fusion_suite/'metadata.json')['status']!='complete':
            raise RuntimeError('Fusion repeats not complete')
        scope=read(fusion_suite/'repeat_scope_audit.json')
        read(fusion_suite/'source_provenance_audit.json')
        fused=read(fusion_suite/'aggregate.json')
        def fusion_row(category,method,attack=None):
            values=[r for r in fused if r['category']==category and r['method']==method and r['attack_or_change']==attack
                    and (r['calibration']=='target_calibration' if category!='cost' else r['calibration'] is None)]
            if len(values)!=1 or values[0]['seeds_completed']!=3:
                raise ValueError((category,method,attack))
            return values[0]
        names=['CSRD','RA_Confidence','CSRD_QF']
        lines += ['', '## 正常分位秩融合：三种子条件重复', '',
                  '保留原CSRD并融合鲁棒类别支持分数。两个分数用243张正常图拟合连续秩映射，另243张设阈值，三种方法同条件比较。主分类器和一次训练的参照编码器固定，重复参考拟合及攻击种子，不等同三次独立对抗训练。候选提出参考了此前目标域探索结果；本组没有用评价攻击拟合融合参数，仍属于探索性比较。', '']
        lines.append(write_table(['方法','AA4 AUROC全部','AA8 AUROC全部','SRAW AUROC全部','自身自适应联合绕过率','正常FPR'],
                     [[name,mean_sd(fusion_row('standard',name,'autoattack_4px'),'auroc_all'),
                       mean_sd(fusion_row('standard',name,'autoattack_8px'),'auroc_all'),mean_sd(fusion_row('standard',name,'sraw'),'auroc_all'),
                       mean_sd(next(r for r in fused if r['category']=='adaptive' and r['method']==name and r['calibration']=='target_calibration'),'joint_bypass_clean_correct',True),
                       mean_sd(fusion_row('standard',name,'autoattack_8px'),'clean_fpr_all',True)] for name in names]))
        setup();fig,axes=plt.subplots(1,2,figsize=(10.5,4.2))
        palette={'CSRD':'#259b96','RA_Confidence':'#b76780','CSRD_QF':'#245a92'}
        for ax,attack_name in zip(axes,['autoattack_4px','autoattack_8px']):
            for name in names:
                cost=fusion_row('cost',name);metric=fusion_row('standard',name,attack_name)
                ax.errorbar(cost['median_ms_mean'],metric['auroc_all_mean'],xerr=cost['median_ms_std'],yerr=metric['auroc_all_std'],
                            fmt='*' if name=='CSRD_QF' else 'o',markersize=12 if name=='CSRD_QF' else 7,
                            color=palette[name],capsize=2,label=name)
            budget=attack_name.split('_')[1][:-2]
            ax.set(xlabel='端到端耗时 / ms每图',ylabel='AUROC',title=f'AutoAttack {budget}/255');ax.grid(alpha=.2);ax.legend(fontsize=8)
        savefig(fig,fusion_suite/'figures/cost_auroc_fusion.png')
        lines += ['',f'![融合成本与检测效果]({(fusion_suite/"figures/cost_auroc_fusion.png").as_posix()})',
                  '', '成本在本组运行中共同计时；新增参照模型计入。该组固定阈值TPR/FPR不能直接套用前面486张阈值校准的表格。高标准AUROC仍不代表自适应攻击无法绕过。',
                  '',f'[融合三种子完整结果]({(fusion_suite/"融合三种子汇总.md").as_posix()})。']
        fusion_children=read(fusion_suite/'children.json')
        geometry_path=resolve_path(fusion_children[0]['directory'])/'fusion_threshold_geometry.json'
        if geometry_path.is_file():
            geometry=read(geometry_path)
            lines += ['',f'首轮接受条件分析：概率对照要求参照模型对主预测类别的支持概率至少为{geometry["standalone_minimum_anchor_support_probability"]:.3f}；融合重新校准后，该分支的等价下限降至{geometry["fusion_minimum_anchor_support_probability"]:.3f}。加入第二项检测条件的同时，各分支门限也随整体误报预算变化。当攻击能压低CSRD分支时，放宽的概率条件可能被利用。这是当前配置的机制解释，不能作为普适鲁棒性结论。']
        changes=list(dict.fromkeys(r['attack_or_change'] for r in fused if r['category']=='natural_change'))
        lines += ['', '同条件下的非恶意变化误报：', '']
        lines.append(write_table(['变化','原CSRD FPR','概率对照FPR','融合FPR','主分类器准确率'],
                     [[change,*[mean_sd(fusion_row('natural_change',name,change),'fpr_all_normal',True) for name in names],
                       mean_sd(fusion_row('natural_change','CSRD',change),'classification_accuracy',True)] for change in changes]))
        raw_path=fusion_suite/'raw_attack_audit_state.json'
        if raw_path.is_file():
            raw=read(raw_path)
            if raw['status']!='complete':
                raise RuntimeError('Finish strengthened adaptive audits before the final report')
            lines += ['', '**更强的候选攻击核验：**对融合版原未绕过样本，额外使用9个错误类别的目标条件分支，优化两项原始接受约束；每步仍以真实预测类别和原融合分数验收。与基础攻击取并集，探测器、正常映射和阈值不变。', '']
            lines.append(write_table(['CSRD_QF攻击条件','联合绕过率','AUROC全部'],
                         [['基础联合PGD（三次）',mean_sd(next(r for r in fused if r['category']=='adaptive' and r['method']=='CSRD_QF' and r['calibration']=='target_calibration'),'joint_bypass_clean_correct',True),
                           mean_sd(next(r for r in fused if r['category']=='adaptive' and r['method']=='CSRD_QF' and r['calibration']=='target_calibration'),'auroc_all')],
                          ['再加目标条件原始约束攻击（三次）',mean_sd(raw,'joint_bypass_clean_correct',True),mean_sd(raw,'auroc_all')]]))
            lines += ['', '额外核验只加强了候选方法的攻击，不能将该行与未执行同一加强搜索的基线直接排序。最终讨论候选自适应风险时采用攻击并集；标准AUROC提升不等于解决自适应绕过。']
    lines += ['', '## 依据与适用范围', '',
              '沿用SOC数据与已检查过的评价来源，17°验证曾参与原分类器选轮，因此这是完整规模探索复评。角色身份无非预期重叠，但共享车辆序列号，不能解释为全新车辆盲测。DoFA、GAP-LID和GAP-MD的统一适配边界见实施方案；ED保留原论文分数方向。',
              '', '已完成版本的AutoAttack使用torchattacks默认内部时间种子；总实验seed控制检测拟合、PGD等随机性，但不能单凭它逐位重生成这些AA输入。同一次AA缓存由各检测器共同评分，原始float32攻击均保留；具体见autoattack_randomness_audit.json。全部执行源码归档后，后续入口已改为显式传入并记录每批内部seed，旧缓存不覆盖，维护前后哈希见post_run_autoattack_seed_maintenance.json。',
              '',f'- [三种子完整汇总]({(suite/"多种子结果汇总.md").as_posix()})',
              f'- [首轮图表与逐项结果]({(first/"研究结果.md").as_posix()})',
              f'- [数据角色审计]({(suite/"data_role_identity_audit.json").as_posix()})',
              f'- [源码与依赖审计]({(suite/"suite_provenance_audit.json").as_posix()})',
              '- 每个子目录均保留配置、日志、阈值、逐图分数、float32攻击见证、重复读取审计、源码快照及JSON/CSV来源。']
    destination=ROOT/'docs/studies/sar_benchmark/结果与结论.md'
    destination.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('SUMMARY_DOCUMENT='+str(destination),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',required=True);parser.add_argument('--optimization');parser.add_argument('--fusion-suite')
    args=parser.parse_args()
    build(resolve_path(args.suite),resolve_path(args.optimization) if args.optimization else None,
          resolve_path(args.fusion_suite) if args.fusion_suite else None)


if __name__=='__main__':
    main()
