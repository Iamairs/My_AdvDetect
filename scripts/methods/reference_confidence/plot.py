"""已完成且独立审计的工程组合结果图；不同评价样本分别标注。"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.utils.config import resolve_path


def interval(k, n):
    return [beta.ppf(.025, k, n-k+1) if k else 0., beta.ppf(.975, k+1, n-k) if k<n else 1.]


def plot_confirmed(source):
    source = resolve_path(source)
    if json.loads((source / 'metadata.json').read_text(encoding='utf-8'))['status'] != 'complete':
        raise ValueError('Confirmation incomplete')
    audit = json.loads((source / 'independent_audit.json').read_text(encoding='utf-8'))
    if audit['phase'] != 'independent_confirmation64' or any(v['recorded'] != v['verified'] for v in audit['methods'].values()):
        raise ValueError('Independent audit incomplete')
    ordinary = json.loads((source / 'ordinary_metrics.json').read_text(encoding='utf-8'))
    aa = json.loads((source / 'ordinary_autoattack_metrics.json').read_text(encoding='utf-8'))
    names = ['lr', 'anchor_margin', 'predicted_margin', 'simple_confidence_max']
    labels = ['完整LR', '原鲁棒参照', '正常拟合参照头', '参照头＋输出幅度']
    colors = ['#9b5562', '#6482a7', '#519b9b', '#d49645']
    plt.rcParams.update({'font.family':'Microsoft YaHei', 'axes.unicode_minus':False, 'pdf.fonttype':42,
                         'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.3))
    panels = []
    for metric, title in [(None, '正常图误报（1000张）'), (ordinary, '普通PGD漏过（原本正确图）'),
                           (aa, '标准AutoAttack漏过（64张）'), ('joint', '完整联合搜索已核验绕过（64张）')]:
        counts=[];sizes=[]
        for name in names:
            if metric is None:
                item=audit['normal']['evaluation'][name];k=item['rejected'];n=item['n']
            elif metric=='joint':
                item=audit['methods'][name];k=item['verified'];n=item['n']
            else:
                item=metric[name];n=item['num_clean_correct'];k=round(item['joint_success_rate_on_clean_correct']*n)
            counts.append(k);sizes.append(n)
        panels.append((title,counts,sizes))
    for ax,(title,counts,sizes) in zip(axes.flat,panels):
        rates=np.array(counts)/sizes*100;limits=np.array([interval(k,n) for k,n in zip(counts,sizes)])*100
        ax.bar(np.arange(4),rates,color=colors,width=.62,zorder=3)
        ax.errorbar(np.arange(4),rates,yerr=np.stack([rates-limits[:,0],limits[:,1]-rates]),fmt='none',ecolor='#303d46',capsize=4,lw=1.2,zorder=4)
        for index,(value,k,n) in enumerate(zip(rates,counts,sizes)):
            ax.text(index,min(limits[index,1]+1.8,108),f'{k}/{n}\n{value:.1f}%',ha='center',va='bottom',fontsize=10)
        ax.set_xticks(np.arange(4),labels,rotation=12,ha='right');ax.set_title(title,pad=13)
        ax.set_ylabel('观测比例（%，越低越好）');ax.grid(axis='y',alpha=.18,zorder=0)
        ax.set_ylim(0, max(12,float(limits.max())+5) if title.startswith('正常') else 118)
    fig.suptitle('冻结工程组合与完整LR：CIFAR-10 / ResNet18 / L∞ 8/255',fontsize=15,y=.985)
    fig.text(.02,.018,'误差线为95%二项区间。普通PGD使用1000评价图中的原本正确图；AA与联合搜索使用同一固定64图。\n联合搜索为PGD/APGD/Square及共同候选并集；有限搜索的未成功不构成鲁棒证书。参照使用额外鲁棒训练和1000万合成图。',fontsize=9,color='#44505b')
    fig.tight_layout(rect=(0,.09,1,.955));directory=source/'figures';directory.mkdir(exist_ok=True)
    for suffix in ('png','pdf'):
        fig.savefig(directory/f'engineering_confirmation.{suffix}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    return directory/'engineering_confirmation.png'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    print(str(plot_confirmed(parser.parse_args().run_dir)))


if __name__=='__main__':
    main()
