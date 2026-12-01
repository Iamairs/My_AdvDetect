"""将已审计的残差失败机制绘成可复查研究图，不外推为像素鲁棒结论。"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.artifacts import save_json
from research.r010_conditional_innovation.heteroscedastic import HeteroscedasticInnovation
from research.r010_conditional_innovation.geometry import minimum_wrong_output_scores


def main():
    source=ROOT/'outputs/conditional_innovation/20261030_201458_conditional-noise-cache-screen_2b7f0c'
    probe=ROOT/'outputs/conditional_innovation/20261030_201657_innovation-image-probe_de6446'
    audit=json.loads((probe/'independent_audit.json').read_text(encoding='utf-8'))
    if any(v['verified']!=v['recorded'] for v in audit['methods'].values()):raise ValueError('Probe not fully audited')
    saved=torch.load(source/'innovation_state.pt',map_location='cpu',weights_only=True);state=saved['state']
    cache=torch.load(ROOT/Path(saved['source_support_run'])/'feature_cache.pt',map_location='cpu',weights_only=True)['clean']
    model=HeteroscedasticInnovation(classes=10,dimension=512,feature_module=state['feature_module'],ridge=state['ridge'],shrinkage=state['shrinkage'],
        variance_hidden=state['variance_hidden'],log_variance_bound=state['log_variance_bound']);model.restore(state)
    thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    correct=cache['logits'].argmax(1).eq(cache['labels'])
    with torch.no_grad():
        center=model.predict(cache['features'])+model.residual_mean
        shared=minimum_wrong_output_scores(center,model.residual_covariance,cache['labels'])['residual_white'][correct]/thresholds['residual_white']['threshold']
        conditional=model.fixed_reference_geometry(cache['features'],cache['labels'])['conditional_white'][correct]/thresholds['conditional_white']['threshold']
    try:font_manager.findfont('Microsoft YaHei',fallback_to_default=False);plt.rcParams['font.family']='Microsoft YaHei'
    except ValueError:pass
    plt.rcParams['axes.unicode_minus']=False
    directory=probe/'figures';directory.mkdir(exist_ok=True)
    fig,axis=plt.subplots(figsize=(8.4,4.7),layout='constrained')
    for values,label,color in [(shared,'共享误差尺度','#2674a6'),(conditional,'按输入预测误差尺度','#d28228')]:
        x=np.sort(values.numpy());axis.plot(x,np.arange(1,len(x)+1)/len(x)*100,label=label,color=color,lw=2)
    axis.axvline(1,color='#333333',ls='--',label='错误输出边界恰好到达接受阈值')
    axis.set(xlabel='固定参照时：最小错误输出残差 / 接受阈值',ylabel='正常开发图累计比例（%）',xlim=(0,5),ylim=(0,100),
        title='接受区域为何能容纳错误输出（950张原本正确图）')
    axis.grid(alpha=.18);axis.legend(loc='lower right',fontsize=9);fig.savefig(directory/'output_acceptance_overlap.png',dpi=180);plt.close(fig)
    metrics=json.loads((probe/'adaptive_metrics.json').read_text(encoding='utf-8'))['methods']
    ordinary=json.loads((source/'ordinary_metrics.json').read_text(encoding='utf-8'))
    control=json.loads((probe/'posthoc_confidence_controls.json').read_text(encoding='utf-8'))
    names=['lr','directional','conditional_directional','simple_confidence_max'];labels=['完整LR','共享尺度残差','输入相关尺度残差','简单置信度组合']
    escape=[(ordinary[n] if n in ordinary else control[n])['joint_success_rate_on_clean_correct']*100 for n in names]
    counts=[metrics[n]['success'] for n in names]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,values,title,ylabel,limit in [(axes[0],escape,'普通PGD','误分类且放行比例（%）',65),(axes[1],counts,'共同池与廉价联合否证','已核验绕过数 / 16',17)]:
        bars=ax.bar(labels,values,color=['#8c8c8c','#2975a4','#d18b2e','#4a8e70'])
        ax.bar_label(bars,fmt='%.2f' if ax==axes[0] else '%d',padding=3,fontsize=9)
        ax.set(title=title,ylabel=ylabel,ylim=(0,limit));ax.tick_params(axis='x',rotation=18);ax.grid(axis='y',alpha=.15)
    fig.savefig(directory/'ordinary_and_joint_failure.png',dpi=180);plt.close(fig)
    facts={'normal_correct_n':int(correct.sum()),'shared_white_output_overlap':float(shared.le(1).float().mean()),
        'conditional_white_output_overlap':float(conditional.le(1).float().mean()),
        'scope':'fixed-reference output-space geometry; not pixel reachability; ordinary1000 and joint16 are different populations',
        'figures':[str(p) for p in directory.glob('*.png')]}
    save_json(probe/'failure_figure_facts.json',facts)
    report='''# R010：为什么正常误差范围仍然放过错误输出

当前16开发图中，共享尺度方向残差有15个有效绕过；输入相关尺度有13个，简单置信度组合和参照仍为9个。全部记录见证已独立重载验收。这些是开发否证，尚不是额外样本确认。

固定参照预测后，共享残差接受椭球在约99.6%的原本正确正常图上仍与某个错误输出区域相交；按输入预测误差尺度将白化版本的比例降到62.4%。这说明输出接受区收紧了，不能推出像素攻击不可达，因为扰动仍可改变参照表示和误差尺度。

共享MSE/白化的16个绕过中，各有14个发生时回归参照仍分类正确。条件白化/方向的13个绕过中，各有11个参照仍正确，参照类别13个全部未变；平均误差标准差约增至原图的1.21/1.24倍，没有观察到超过2倍的整体尺度膨胀。因此不能把失败主要归因于攻击无限放大方差，输出接受区域本身仍然较宽。

![固定参照的输出接受区](figures/output_acceptance_overlap.png)

![普通提升与自适应失败](figures/ordinary_and_joint_failure.png)

图中普通攻击分母为同一1000开发图中原本正确的950图；联合列为16开发原图。各方法实际正常FPR不同：共享方向5.1%、条件方向4.5%、简单组合5.3%、LR5.2%，均以独立1000正常图的名义5%目标校准。不能将两组样本直接对应，也不能用这16图的小差值宣称稳定独立增益。

固定参照下，白化错误输出边界下确界可按各错误类半空间计算，并已与独立SciPy约束优化核验。该计算仅描述输出空间，不是图像空间鲁棒证书。代码与状态、阈值及已审计像素见证均保留在本机运行目录。
'''
    (probe/'failure_report.md').write_text(report,encoding='utf-8')
    print(str(probe/'failure_report.md'))


if __name__=='__main__':main()
