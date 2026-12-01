"""R007普通攻击提升与联合失败的报告；补充高置信度异常对照。"""
from pathlib import Path
import argparse
import json
import sys
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import save_json
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.mechanisms.common import margin
from scripts.studies.layer_contribution.run_layer_contribution import paired_bootstrap


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();directory=resolve_path(args.run_dir);config=load_config(directory/'config.yaml')
    metrics=json.loads((directory/'ordinary_metrics.json').read_text(encoding='utf-8'))
    adaptive=json.loads((directory/'adaptive_metrics.json').read_text(encoding='utf-8'))
    cached=torch.load(directory/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
    values=np.load(directory/'scores.npz');cp=values['clean_predictions'];ap=values['adv_predictions'];y=values['labels']
    cc=cached['calibration']['logits'].argmax(1).eq(cached['calibration']['labels']).numpy()
    controls={}
    for name,fn in [('margin_high',lambda l:margin(l,l.argmax(1))),('logit_norm_high',lambda l:l.norm(dim=1))]:
        scored={k:fn(v['logits']).numpy() for k,v in cached.items()}
        tau=calibrate_threshold(scored['calibration'][cc],config['evaluation']['target_fpr'])
        controls[name]=detection_metrics(scored['test'],scored['adversarial'],cp,ap,y,tau)
    save_json(directory/'posthoc_confidence_controls.json',{'scope':'posthoc_ordinary_only_no_own_adaptive_attack','metrics':controls})
    thresholds=json.loads((directory/'calibration.json').read_text(encoding='utf-8'))
    a=(ap!=y)&(values['adversarial__amp']<=thresholds['amp']['threshold'])
    b=(ap!=y)&(values['adversarial__full']<=thresholds['full']['threshold'])
    paired=paired_bootstrap(a[cp==y],b[cp==y],config['saliency_study']['bootstrap_repetitions'],config['seed'])
    save_json(directory/'amp_vs_full.json',paired)
    figdir=directory/'figures';figdir.mkdir(exist_ok=True)
    names=['lr','amp','pattern','full','normal_joint','normal_max'];x=np.arange(len(names))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].bar(x,[100*metrics[n]['joint_success_rate_on_clean_correct'] for n in names],label='Standard PGD')
    axes[0].set_ylabel('Wrong-and-accepted / clean-correct (%)');axes[0].set_title('Ordinary PGD: 1000 development images')
    axes[1].bar(x,[100*adaptive['methods'][n]['verified']/adaptive['methods'][n]['n'] for n in names],color='#b84040')
    axes[1].set_ylabel('Common-pool joint success (%)');axes[1].set_title('Adaptive probe: 16 shared originals')
    for ax in axes:ax.set_xticks(x,names,rotation=25);ax.set_ylim(0,108)
    fig.tight_layout();fig.savefig(figdir/'ordinary_vs_joint.png',dpi=160);plt.close(fig)
    lines=['# R007：显著证据统计的普通收益与自适应失败','','本方法是ML-SAFE启发的适配探索，不是论文复现。完整LR、同一冻结分类器、同一2,000正常校准图、同一1,000开发原图与PGD，L∞=8/255、20步。开发原图来自官方test前1,000，950张原本分类正确；剩余9,000未被本次方法读取。','',
           '| 版本 | 普通AUROC（正确正常/成功攻击） | 实际正常FPR | 普通攻击漏过率 | 联合见证已核验 |','|---|---:|---:|---:|---:|']
    for n in names:
        m=metrics[n];j=adaptive['methods'][n]
        lines.append(f'| {n} | {100*m["auroc_paper_protocol"]:.2f}% | {100*m["clean_fpr"]:.1f}% | {100*m["joint_success_rate_on_clean_correct"]:.2f}% | {j["verified"]}/{j["n"]} |')
    lines+=['','幅度单独仅使用每层一个log-RMS；pattern去掉原始幅度，保留其余空间/符号统计；full为39维联合。normal_joint/max只使用正常类条件统计，其实际FPR约17%，未满足正常可用性，不当作有效改进。','',
        f'幅度→full的普通漏过率改善为{100*paired["baseline_minus_method"]:.3f}个百分点，未校正95%区间[{100*paired["interval"][0]:.3f},{100*paired["interval"][1]:.3f}]。',
        '因此原始强度已经解释了大部分普通攻击收益，空间统计的额外收益尚不明确；这不是对语义解释有效性的证明。','',
        '## 简单置信度对照','','这些对照事后补充，只报告同一普通PGD，不据此声称它们有自适应能力。','',
        '| 对照 | AUC | 正常FPR | 普通漏过率 |','|---|---:|---:|---:|']
    for n,m in controls.items():lines.append(f'| {n} | {100*m["auroc_paper_protocol"]:.2f}% | {100*m["clean_fpr"]:.1f}% | {100*m["joint_success_rate_on_clean_correct"]:.2f}% |')
    lines+=['','## 为什么不接受为完成','','联合优化真实分类目标与实际检测分数，完整通过CAM内部求导路径回传；最多60步、3错误目标、1重启、lambda=[1,.1,10]，逐点真实argmax验收并跨方法共用候选。full从普通PGD热启动后，每个4图批次只增加2～3步即全部成功，不能把普通PGD提升当成鲁棒性。','',
        'float64真实网络小步方向差分最小相对误差约5.08e-8；较大步长会跨过ReLU/解释梯度分段区域。独立重新加载状态后8方法×16图共128个见证全部核验通过。16/16只是这些开发图的反例，不外推总体成功率。','',
        '## LR历史状态兼容','','公共加载器没有放宽。研究专用桥接只接受指定旧权重、明确旧源码绑定和完全匹配的数据/权重/切分，另与历史2,000校准+1,000正常+1,000PGD存档逐点比较：历史批次一致时分数差为0。前1,000子集的最后8图复原历史16图批次后做等价核验；部署仍按当前实际批次评分。','',
        '## 后续','','R007作为失败对照保留。下一轮验证外部鲁棒语义参照，必须设置其单独使用基线，明确额外预训练资源；不把已有鲁棒训练的能力算作新的显著统计贡献。','',
        f'![普通与联合对照]({(figdir/"ordinary_vs_joint.png").as_posix()})','',
        '主要产物：saliency_state.pt、evaluation_inputs.pt、baseline_lr_forward_audit.json、ordinary_metrics.json、adaptive_metrics.json、independent_audit.json及全部联合候选。']
    (directory/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(directory/'report.md')


if __name__=='__main__':main()
