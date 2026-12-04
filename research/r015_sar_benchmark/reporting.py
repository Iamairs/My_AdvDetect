"""Scientific plots and auditable Markdown/CSV summaries from measured outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from advdetect.utils.artifacts import save_json
from .core import stack_data


ORDER = ['FS','LID','MD','LR','ED','DoFA','CSRD','CSRD_selected']
COLORS = dict(zip(ORDER, ['#8f6bb3','#8b6845','#5f7d3c','#d49a39','#688ba8','#b76780','#259b96','#245a92']))


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, percent=False):
    return '—' if value is None else f'{value*100:.2f}%' if percent else f'{value:.4f}'


def write_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |',
                       *['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]])


def setup():
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False,
                         'axes.spines.top':False, 'axes.spines.right':False, 'figure.facecolor':'white',
                         'axes.facecolor':'white', 'font.size':10, 'savefig.dpi':200})


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def confidence_intervals(config, directory, normal):
    repeats = int(config['evaluation'].get('bootstrap_repeats', 0))
    if not repeats:
        return []
    rng = np.random.default_rng(int(config['seed']))
    rows = []
    for attack in ('pgd_8px','autoattack_8px','sraw'):
        scored = torch.load(directory/'scores'/f'{attack}.pt', map_location='cpu', weights_only=False)
        for name in ORDER:
            clean, adv = normal[name]['evaluation']['scores'].numpy(), scored[name]['scores'].numpy()
            values = []
            for _ in range(repeats):
                indices = rng.integers(0,len(clean),len(clean))
                values.append(roc_auc_score(np.r_[np.zeros(len(clean)),np.ones(len(clean))],np.r_[clean[indices],adv[indices]]))
            rows.append({'method':name,'attack':attack,'auroc':float(roc_auc_score(np.r_[np.zeros(len(clean)),np.ones(len(clean))],np.r_[clean,adv])),
                         'paired_bootstrap_low':float(np.quantile(values,.025)), 'paired_bootstrap_high':float(np.quantile(values,.975)),
                         'repeats':repeats,'scope':'paired_sample_uncertainty_not_independent_replication'})
    save_json(directory/'bootstrap_intervals.json',rows)
    return rows


def log_score_distributions(directory,normal,thresholds):
    """Keep every score while unfolding a long-tailed distribution visually."""
    setup();fig,axes=plt.subplots(1,3,figsize=(14,3.8))
    for ax,attack,title in zip(axes,['pgd_8px','autoattack_8px','sraw'],['PGD 8/255','AutoAttack 8/255','SRAW空间形变']):
        pair=torch.load(directory/'scores'/f'{attack}.pt',map_location='cpu',weights_only=False)['CSRD']
        clean=normal['CSRD']['evaluation'];correct=clean['logits'].argmax(1).eq(clean['labels'])
        success=correct & pair['logits'].argmax(1).ne(clean['labels'])
        c,a=clean['scores'][correct].numpy(),pair['scores'][success].numpy()
        if min(c.min(),a.min() if len(a) else c.min())<=-1:
            raise ValueError('log1p display requires scores greater than -1; never silently clip')
        c,a=np.log1p(c),np.log1p(a)
        combined=np.r_[c,a];low,high=float(combined.min()),float(combined.max())
        bins=np.linspace(low,max(high+1e-8,low+1e-6),48)
        ax.hist(c,bins=bins,density=True,alpha=.75,color='#259b96',label=f'正常分类正确 n={len(c)}')
        if len(a):
            ax.hist(a,bins=bins,density=True,alpha=.65,color='#db9776',label=f'成功攻击 n={len(a)}')
        tau=thresholds['CSRD']['target_calibration']['threshold']
        ax.axvline(np.log1p(tau),color='#283b50',ls='--',label=f'原尺度校准阈值 τ={tau:.3f}')
        ax.set(title=title,xlabel='log(1 + CSRD异常分数)',ylabel='变换后分数的概率密度')
        ax.legend(fontsize=7);ax.grid(axis='y',alpha=.15)
    savefig(fig,directory/'figures/score_distributions_log1p.png')


def failure_visualization(config, directory, methods, data, device, normal, thresholds, figures, name='CSRD'):
    detector = methods[name]
    clean = normal[name]['evaluation']
    x, y, ids = stack_data(data['evaluation'])
    tau = thresholds[name]['target_calibration']['threshold']
    fp = torch.where(clean['scores']>tau)[0]
    fp = fp[clean['scores'][fp].argsort(descending=True)][:3].tolist()
    union_path=directory/'scores'/f'adaptive_union_{name}.pt'
    adaptive = torch.load(union_path if union_path.is_file() else directory/'scores'/f'adaptive_{name}.pt', map_location='cpu', weights_only=False)
    position = adaptive['positions']
    good = clean['logits'][position].argmax(1).eq(y[position])
    wrong = adaptive['logits'].argmax(1).ne(y[position])
    misses = torch.where(good & wrong & adaptive['scores'].le(tau))[0]
    misses = misses[adaptive['scores'][misses].argsort()][:3].tolist()
    adversarial = {}
    if misses:
        wanted = {int(adaptive['ids'][i]) for i in misses}
        if 'images' in adaptive:
            adversarial={int(identity):image for identity,image in zip(adaptive['ids'],adaptive['images']) if int(identity) in wanted}
        else:
            for path in (directory/'adaptive'/name).glob('*.pt'):
                payload = torch.load(path,map_location='cpu',weights_only=False)
                for identity, image in zip(payload['ids'],payload['images']):
                    if int(identity) in wanted:
                        adversarial[int(identity)] = image
    cases = [('正常误报',i,x[i]) for i in fp] + [('自适应漏检',int(position[i]),adversarial[int(adaptive['ids'][i])]) for i in misses]
    if not cases:
        return
    fig, axes = plt.subplots(len(cases),4,figsize=(12,2.5*len(cases)),squeeze=False)
    records = []
    for row,(kind,index,image) in enumerate(cases):
        comparison=x[index]
        reference_id=None
        labels=('原图','待测')
        titles=[f'原图 / 真值 {detector.model.classes[int(y[index])]}',
                kind, '|像素差异|']
        if kind=='正常误报':
            with torch.no_grad():
                out,_,_,weight,_=detector.details(image[None].to(device))
            reference_id=int(detector.detector.reference_ids['shared'][int(out[0].argmax())][int(weight[0].argmax())])
            comparison=data['fit'].dataset[reference_id][0]
            labels=('最高权重参考图','误报输入图')
            displayed=[image[0],comparison[0],(image-comparison).abs()[0]]
            titles=[f'正常误报 / 真值 {detector.model.classes[int(y[index])]}',
                    f'最高权重训练参考 ID={reference_id}', '|输入−参考|']
        else:
            displayed=[x[index,0],image[0],(image-x[index]).abs()[0]]
        pair=torch.stack([comparison,image]).to(device)
        with torch.no_grad():
            logits, scores, residuals, weights, gap=detector.details(pair)
        if kind=='自适应漏检':
            titles[1]=f'{kind} / 预测 {detector.model.classes[int(logits[1].argmax())]}'
        for column,(ax,img,title) in enumerate(zip(axes[row,:3],displayed,titles)):
            ax.imshow(img,cmap='magma' if column==2 else 'gray')
            ax.set_title(title,fontsize=9)
            ax.axis('off')
        xs=np.arange(residuals.shape[1]);r=residuals.cpu().numpy()
        axes[row,3].bar(xs-.17,r[0],.34,label=labels[0],color='#259b96')
        axes[row,3].bar(xs+.17,r[1],.34,label=labels[1],color='#d49a39')
        axes[row,3].set_xticks(xs,[f'层{s}' for s in detector.config['stages']])
        axes[row,3].set_title(f'S={scores[1]:.3f} / τ={tau:.3f}',fontsize=9)
        axes[row,3].set_ylabel('维度归一化拟合残差')
        axes[row,3].legend(fontsize=7)
        category=int(logits[1].argmax())
        top=weights[1].topk(5)
        records.append({'type':kind,'evaluation_id':int(ids[index]),'label':int(y[index]),
                        'comparison_role':'highest_weight_training_reference' if reference_id is not None else 'unperturbed_original',
                        'comparison_reference_id':reference_id,
                        'predictions':logits.argmax(1).cpu().tolist(),'scores':scores.cpu().tolist(),
                        'layer_residuals':residuals.cpu().tolist(),'qp_gap':gap.cpu().tolist(),
                        'top_reference_ids':detector.detector.reference_ids['shared'][category][top.indices.cpu()].tolist(),
                        'top_reference_weights':top.values.cpu().tolist()})
    savefig(fig,figures/'failure_examples.png')
    save_json(directory/'failure_diagnostics.json',records)


def report(config, directory, methods, data, device):
    setup()
    figures=directory/'figures';figures.mkdir(exist_ok=True)
    saved=torch.load(directory/'normal_scores.pt',map_location='cpu',weights_only=False)
    normal,thresholds=saved['scores'],saved['thresholds']
    tables={name:load_json(directory/f'{name}_metrics.json') for name in ('standard','adaptive','natural_change','cost','ablation')}
    for name,rows in tables.items():
        export_csv(directory/f'{name}_metrics.csv',rows)
    intervals=confidence_intervals(config,directory,normal)
    if intervals:
        export_csv(directory/'bootstrap_intervals.csv',intervals)
    attack_names=['pgd_8px','autoattack_8px','sraw']
    fig,axes=plt.subplots(1,3,figsize=(14,4.1))
    for ax,attack in zip(axes,attack_names):
        scores=torch.load(directory/'scores'/f'{attack}.pt',map_location='cpu',weights_only=False)
        for name in ORDER:
            c,a=normal[name]['evaluation']['scores'].numpy(),scores[name]['scores'].numpy()
            truth=np.r_[np.zeros(len(c)),np.ones(len(a))]
            fpr,tpr,_=roc_curve(truth,np.r_[c,a])
            ax.plot(fpr,tpr,label=f'{name}: {roc_auc_score(truth,np.r_[c,a]):.3f}',color=COLORS[name],lw=1.7)
        ax.plot([0,1],[0,1],'--',color='.7',lw=1)
        ax.set(title=attack,xlabel='正常误报率 FPR',ylabel='攻击检出率 TPR',xlim=(0,1),ylim=(0,1.02))
        ax.legend(fontsize=7,loc='lower right');ax.grid(alpha=.15)
    savefig(fig,figures/'roc.png')
    fig,axes=plt.subplots(1,3,figsize=(14,3.8))
    for ax,attack in zip(axes,attack_names):
        pair=torch.load(directory/'scores'/f'{attack}.pt',map_location='cpu',weights_only=False)['CSRD']
        c=normal['CSRD']['evaluation'];mask=c['logits'].argmax(1).eq(c['labels'])
        success=mask & pair['logits'].argmax(1).ne(c['labels'])
        clean,adversarial=c['scores'][mask].numpy(),pair['scores'][success].numpy()
        combined=np.r_[clean,adversarial]
        bins=np.linspace(combined.min(),combined.max()+1e-8,35)
        ax.hist(clean,bins=bins,density=True,alpha=.75,color='#259b96',label=f'正常分类正确 n={len(clean)}')
        if len(adversarial):
            ax.hist(adversarial,bins=bins,density=True,alpha=.65,color='#db9776',label=f'成功攻击 n={len(adversarial)}')
        ax.axvline(thresholds['CSRD']['target_calibration']['threshold'],color='#283b50',ls='--',label='独立目标域正常校准阈值')
        ax.set(title=attack,xlabel='CSRD异常分数',ylabel='概率密度');ax.legend(fontsize=7);ax.grid(axis='y',alpha=.15)
    savefig(fig,figures/'score_distributions.png')
    log_score_distributions(directory,normal,thresholds)
    selected=[r for r in tables['standard'] if r['calibration']=='target_calibration' and r['attack']=='autoattack_8px']
    costs={r['method']:r for r in tables['cost']}
    fig,ax=plt.subplots(figsize=(7.4,4.8))
    for row in selected:
        name=row['method'];t=costs[name]['median_ms']
        ax.scatter(t,row['auroc_all'],s=150 if name.startswith('CSRD') else 70,marker='*' if name.startswith('CSRD') else 'o',color=COLORS[name])
        ax.annotate(name,(t,row['auroc_all']),xytext=(5,5 if name!='CSRD_selected' else -13),textcoords='offset points',fontsize=8)
    ax.set(xscale='log',xlabel='端到端推理耗时 / ms每图（batch=1）',ylabel='AUROC',title='MSTAR / ResNet18 · AutoAttack 8/255')
    ax.grid(alpha=.25);savefig(fig,figures/'cost_auroc.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    names=list(dict.fromkeys(r['method'] for r in tables['ablation']))
    for attack in attack_names:
        vals={r['method']:r for r in tables['ablation'] if r['attack']==attack}
        axes[0].plot(range(len(names)),[vals[n]['auroc_all'] for n in names],'-o',label=attack,ms=4)
    axes[0].set_xticks(range(len(names)),[n.replace('CSRD_','') for n in names],rotation=40,ha='right')
    axes[0].set(ylabel='AUROC',title='预先声明的层组合与空间池化消融');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    adaptive=[r for r in tables['adaptive'] if r['calibration']=='target_calibration']
    axes[1].bar([r['method'] for r in adaptive],[100*r['joint_bypass_clean_correct'] for r in adaptive],color=[COLORS[r['method']] for r in adaptive])
    axes[1].tick_params(axis='x',rotation=40);axes[1].set(ylabel='联合绕过率 / %',title='各检测器自身的白盒联合攻击（越低越好）',ylim=(0,105))
    savefig(fig,figures/'ablation_adaptive.png')
    changes=list(dict.fromkeys(r['change'] for r in tables['natural_change']))
    fig,ax=plt.subplots(figsize=(12,4))
    matrix=np.array([[next(r['fpr_all_normal'] for r in tables['natural_change'] if r['method']==m and r['change']==c and r['calibration']=='target_calibration') for c in changes] for m in ORDER])
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlOrRd',aspect='auto')
    ax.set_yticks(range(len(ORDER)),ORDER);ax.set_xticks(range(len(changes)),changes,rotation=30,ha='right')
    ax.set_title('非恶意变化下的误报率：统计/几何代理，不是真实重新成像')
    fig.colorbar(im,ax=ax,label='FPR');savefig(fig,figures/'natural_false_alarms.png')
    failure_visualization(config,directory,methods,data,device,normal,thresholds,figures)
    manifest=load_json(directory/'data_manifest.json');selection=load_json(directory/'frozen_csrd_selection.json')
    lines=['# MSTAR / ResNet18 统一对抗检测实验结果','',
           f'实验范围：`{config["evaluation"]["scope"]}`；种子{config["seed"]}。',
           f'训练参考{manifest["counts"]["fit"]}张；监督检测拟合{manifest["counts"]["supervised_fit"]}张正常图及其攻击版本；开发{manifest["counts"]["development"]}张；17°正常校准160张；15°正常校准486张；15°评价{manifest["counts"]["evaluation"]}张。',
           '', '**解释边界：**沿用官方数据且目标评价源曾用于过去的算法探索；17°验证曾参与分类器选轮。结果是完整规模探索适配与比较，不能称为新的独立盲测或原论文表格复现。',
           '',f'CSRD开发集冻结选择：`{selection["winner"]}`。选择依据不含目标评价分数；是否真正改善以测得结果为准。','',
           '## 攻击有效性','',
           '各检测器使用同一主分类器与同一批标准攻击输出；ASR以原本分类正确的样本为分母。', '']
    lines.append(write_table(['攻击','输出数','原图准确率','攻击输出准确率','ASR'],
                 [[r['attack'],r['n'],fmt(r['clean_accuracy'],True),fmt(r['adversarial_accuracy'],True),fmt(r['asr_clean_correct'],True)]
                  for r in tables['standard'] if r['method']=='FS' and r['calibration']=='target_calibration']))
    lines += ['', '## 标准攻击：目标域正常校准阈值','',
           '异常分数越大越异常，AUROC越高表示区分能力越强；成功口径仅以clean-correct正常图与成功攻击计算。实测FPR是评价集误报，不强行设成5%。', '']
    lines.append(write_table(['方法','攻击','AUROC全部','AUROC成功口径','TPR@经验FPR≤5%','固定阈值TPR（成功）','实测正常FPR'],
                 [[r['method'],r['attack'],fmt(r['auroc_all']),fmt(r['auroc_clean_correct_vs_successful']),
                   fmt(r['tpr_at_empirical_fpr5_successful'],True),fmt(r['tpr_successful'],True),fmt(r['clean_fpr_all'],True)]
                  for r in tables['standard'] if r['calibration']=='target_calibration']))
    transfer = {
        (r['method'], r['calibration']): r for r in tables['standard']
        if r['attack'] == 'autoattack_8px'
    }
    lines += ['', '### 阈值迁移与误报', '',
              '下面均在同一15°正常评价集上计算。17°阈值直接迁移与使用486张15°正常图重新校准是两个部署条件；重新校准不改变AUROC，但会改变固定阈值的检出率和误报率。', '']
    lines.append(write_table(['方法','17°阈值直接迁移FPR','15°正常校准后FPR'],
                 [[name, fmt(transfer[(name,'source_calibration')]['clean_fpr_all'],True),
                   fmt(transfer[(name,'target_calibration')]['clean_fpr_all'],True)] for name in ORDER]))
    lines += ['','经验ROC操作点只描述测试分数排序；部署阈值始终来自独立正常校准，不从评价集反求。PGD/AA是4/255、8/255的Linf威胁，SRAW是单列的TPS空间形变威胁，不能按同一像素预算解释。',
              '', '![ROC](figures/roc.png)','','![分数分布](figures/score_distributions_log1p.png)',
              '', '图按正常分类正确/攻击成功口径绘制。为保留所有长尾样本并展开主体，横轴显示log(1+S)，阈值同步变换；判决与表格指标仍使用原分数。[原尺度全范围图](figures/score_distributions.png)。','',
              '## 自适应攻击','',
              '针对各检测器自身分数和同一目标域冻结阈值进行联合PGD，并追加非铰链分数降低搜索；逐步保留真实误分类见证。FS明确使用BPDA，CSRD使用收敛QP的envelope梯度。以下是搜索找到的绕过结果，不是鲁棒性证明。CSV中source_calibration行仅是这些见证换用17°阈值的交叉评分。','']
    lines.append(write_table(['方法','攻击样本数','ASR','联合绕过率','AUROC全部','成功攻击检出率'],
                 [[r['method'],r['n'],fmt(r['asr_clean_correct'],True),fmt(r['joint_bypass_clean_correct'],True),fmt(r['auroc_all']),fmt(r['tpr_successful'],True)] for r in adaptive]))
    lines += ['','![消融及自适应](figures/ablation_adaptive.png)','','## 耗时与存储','']
    lines.append(write_table(['方法','中位耗时 / ms每图','P95 / ms','额外常驻张量 / MiB'],
                 [[r['method'],f'{r["median_ms"]:.3f}',f'{r["p95_ms"]:.3f}',f'{r["extra_persistent_tensor_bytes"]/2**20:.3f}'] for r in tables['cost']]))
    lines += ['','耗时包含分类器，batch=1，在同一批24张正常图上GPU同步计时并预热；存储是去除共享分类器后的唯一常驻张量字节数，包含本实现缓存，不含外部求解库内部工作区，不是训练峰值显存或压缩文件大小。',
              '', '![耗时与AUROC](figures/cost_auroc.png)','','## 正常变化与失败样本','',
              '幅度域斑点噪声由已验证Phoenix幅度平面施加统计乘性噪声后重新映射；其他噪声、位移、增益和零位移TPS均为明确标注的对照，不代表回波或真实物理重新成像。',
              '', '![正常变化误报](figures/natural_false_alarms.png)']
    if (figures/'failure_examples.png').is_file():
        lines += ['','![误报与漏检](figures/failure_examples.png)',
                  '', '图中选取分数最高的至多3个误报和分数最低的至多3个自适应漏检，不代表随机样本分布。误报行展示正常输入及其最高权重训练参考；漏检行展示原图与对抗图。逐层残差分别按各图自己的预测类别参考库计算，柱高变化可能包含参考类别变化的影响。差异图单独归一化显示；输入与参考的差异不是对抗扰动。']
    lines += ['','## 方法适配与复现边界','',
              '- FS：5-bit量化和2×2中值滤波；LID：GAP阶段特征、k=20、监督逻辑回归，拟合查询从参考池排除；MD：GAP类均值、共享收缩协方差、按拟合距离尺度等权融合。后两者为明确记录的统一基线适配。',
              '- LR：复用已冻结的官方架构适配l124检查点；ED：负logsumexp，未实现FED微调分支。DoFA：按论文遮挡/IQR/逻辑回归/NSGA-II重建，使用MSTAR/ResNet18展平stage特征与受资源约束的搜索；仅用PGD8拟合一份检测器跨攻击评价，不是DoFA-SA按攻击分别拟合，也不是DoFA-1/2混合训练，不能称为FUSAR-Ship/ResNet101原表复现。',
              '- SRAW：官方代码固定提交和关键更新数值对照通过；按单图控制点执行。保留作者align_corners=False采样方式，因此额外报告零位移TPS对照。未将其视为回波域或物理攻击。',
              '', '原始依据与每个数字的追溯文件：config.yaml、classifier.json、data_audit.json、data_manifest.json、thresholds.json、dofa_search.json、frozen_csrd_selection.json、各*_metrics.json/CSV、逐图scores/及float32 attacks/adaptive缓存。']
    (directory/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT=' + str(directory/'研究结果.md'),flush=True)


def report_robust(config,directory,methods,data,device):
    setup()
    robust_colors={'CSRD':'#259b96','RA_Confidence':'#b76780','CSRD_RA':'#245a92'}
    figures=directory/'figures';figures.mkdir(exist_ok=True)
    standard=load_json(directory/'standard_metrics.json')
    adaptive=load_json(directory/'adaptive_metrics.json')
    natural=load_json(directory/'natural_change_metrics.json')
    costs=load_json(directory/'cost_metrics.json')
    for name,rows in [('standard',standard),('adaptive',adaptive),('natural_change',natural),('cost',costs)]:
        export_csv(directory/f'{name}_metrics.csv',rows)
    saved=torch.load(directory/'normal_scores.pt',map_location='cpu',weights_only=False)
    normal,thresholds=saved['scores'],saved['thresholds']
    history=load_json(directory/'anchor_training_history.json')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,attack in zip(axes,['pgd_8px','autoattack_8px','sraw']):
        scored=torch.load(directory/'scores'/f'{attack}.pt',map_location='cpu',weights_only=False)
        for method,color in robust_colors.items():
            c=normal[method]['evaluation']['scores'].numpy();a=scored[method]['scores'].numpy()
            truth=np.r_[np.zeros(len(c)),np.ones(len(a))]
            fpr,tpr,_=roc_curve(truth,np.r_[c,a])
            ax.plot(fpr,tpr,label=f'{method}: {roc_auc_score(truth,np.r_[c,a]):.3f}',color=color)
        ax.plot([0,1],[0,1],'--',color='.7');ax.legend(fontsize=8)
        ax.set(title=attack,xlabel='正常误报率 FPR',ylabel='攻击检出率 TPR');ax.grid(alpha=.2)
    savefig(fig,figures/'robust_reference_roc.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    axes[0].plot([r['epoch'] for r in history],[r['development_clean_accuracy'] for r in history],'-o',label='参照模型正常识别')
    axes[0].plot([r['epoch'] for r in history],[r['development_pgd20_robust_accuracy'] for r in history],'-o',label='参照模型PGD20识别')
    axes[0].set(xlabel='微调轮次',ylabel='开发集识别准确率',ylim=(0,1.02));axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    rows=[r for r in adaptive if r['calibration']=='target_calibration']
    axes[1].bar([r['method'] for r in rows],[100*r['joint_bypass_clean_correct'] for r in rows],color=[robust_colors[r['method']] for r in rows])
    axes[1].set(ylabel='联合绕过率 / %',ylim=(0,105),title='各自完整流程的自适应攻击（越低越好）')
    savefig(fig,figures/'robust_reference_training_adaptive.png')
    failure_visualization(config,directory,methods,data,device,normal,thresholds,figures,name='CSRD_RA')
    lines=['# CSRD鲁棒参照优化对照','',
           '**原分类器不变；CSRD_RA增加一个经过对抗微调的ResNet18参考编码器。**参考特征来自该编码器，参考类别仍取原分类器实际预测。增加的网络和训练成本必须计入，不能当同成本单网络改进。',
           '', 'RA_Confidence使用相同的两个网络，以参照模型对主分类器预测类别的负对数概率直接检测，不使用QP。它用于检验提升是否主要来自新增的鲁棒模型，避免把全部收益归因于共同参考约束。三种方法分别接受针对自身完整分数的自适应攻击。',
           '', '参照模型仅使用17°训练与开发角色选择epoch；15°目标域只作正常校准和既有评价。评价来源已参与过去研究，因此这是明确标注的探索性优化，不是新的独立盲测。',
           '', '## 标准攻击','']
    lines.append(write_table(['方法','攻击','AUROC全部','AUROC成功口径','成功攻击TPR','实测正常FPR'],
                 [[r['method'],r['attack'],fmt(r['auroc_all']),fmt(r['auroc_clean_correct_vs_successful']),fmt(r['tpr_successful'],True),fmt(r['clean_fpr_all'],True)]
                  for r in standard if r['calibration']=='target_calibration']))
    lines += ['','![ROC](figures/robust_reference_roc.png)','','## 自适应攻击','']
    lines.append(write_table(['方法','样本数','联合绕过率','AUROC全部','成功攻击检出率'],
                 [[r['method'],r['n'],fmt(r['joint_bypass_clean_correct'],True),fmt(r['auroc_all']),fmt(r['tpr_successful'],True)] for r in rows]))
    lines += ['','![开发过程与联合攻击](figures/robust_reference_training_adaptive.png)',
              '', '左图是参照模型自身的分类指标，右图才是检测流程的联合绕过指标，两者不能混用。自适应攻击保留原分类器、参照编码器和QP值对输入的实际梯度；只说明给定搜索找到的绕过，不提供鲁棒性证书。',
              '', '## 成本','']
    lines.append(write_table(['方法','中位耗时 / ms每图','P95 / ms','额外常驻张量 / MiB'],
                 [[r['method'],f'{r["median_ms"]:.3f}',f'{r["p95_ms"]:.3f}',f'{r["extra_persistent_tensor_bytes"]/2**20:.3f}'] for r in costs]))
    lines += ['','batch=1，包含主分类器，GPU同步计时。常驻张量字节不包含外部求解库内部工作区，不能当峰值显存。']
    if (figures/'failure_examples.png').is_file():
        lines += ['', '![失败样本及各自预测类别下的逐层残差](figures/failure_examples.png)']
    lines += ['', '正常变化结果见natural_change_metrics.csv；完整数值、配置、拟合与选轮曲线、每条攻击见证和阈值均保留在本目录。']
    (directory/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def fusion_component_plot(directory,methods,normal,thresholds,device,figures):
    from .experiment import collect
    fusion=methods['CSRD_QF']
    evaluation_ids=load_json(directory/'data_manifest.json')['ids']['evaluation']
    position_by_id={int(identity):i for i,identity in enumerate(evaluation_ids)}
    standard=torch.load(directory/'scores/autoattack_4px.pt',map_location='cpu',weights_only=False)
    union_path=directory/'scores/adaptive_union_CSRD_QF.pt'
    adaptive=torch.load(union_path if union_path.is_file() else directory/'scores/adaptive_CSRD_QF.pt',map_location='cpu',weights_only=False)
    if 'images' in adaptive:
        images,ids=adaptive['images'],adaptive['ids']
    else:
        payloads=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((directory/'adaptive/CSRD_QF').glob('*.pt'))]
        images=torch.cat([p['images'] for p in payloads]);ids=torch.cat([p['ids'] for p in payloads])
    if not torch.equal(ids,adaptive['ids']):
        raise AssertionError('Fusion component plot ID mismatch')
    _,a=collect(methods['CSRD'],images,device,batch=4)
    _,b=collect(methods['RA_Confidence'],images,device,batch=4)
    with torch.no_grad():
        mapped_a=fusion.csrd_rank(a);mapped_b=fusion.confidence_rank(b)
    torch.testing.assert_close(torch.maximum(mapped_a,mapped_b),adaptive['scores'],atol=1e-5,rtol=1e-4)
    groups=[('正常输入',normal['CSRD']['evaluation']['scores'],normal['RA_Confidence']['evaluation']['scores'],'#259b96',.18,8),
            ('AutoAttack4输出',standard['CSRD']['scores'],standard['RA_Confidence']['scores'],'#d49a39',.22,9)]
    fig,ax=plt.subplots(figsize=(7,5.5));records=[]
    for name,left,right,color,alpha,size in groups:
        with torch.no_grad():
            u=fusion.csrd_rank(left).cpu().numpy();v=fusion.confidence_rank(right).cpu().numpy()
        ax.scatter(u,v,s=size,alpha=alpha,color=color,label=f'{name} n={len(u)}',rasterized=True)
        records.extend({'group':name,'evaluation_position':i,'evaluation_id':int(evaluation_ids[i]),
                        'csrd_rank':float(x),'confidence_rank':float(y)} for i,(x,y) in enumerate(zip(u,v)))
    u,v=mapped_a.numpy(),mapped_b.numpy()
    adaptive_label='加强自适应输出' if union_path.is_file() else '基础自适应输出'
    ax.scatter(u,v,s=18,alpha=.55,color='#7f508e',label=f'{adaptive_label} n={len(u)}',rasterized=True)
    records.extend({'group':adaptive_label,'evaluation_position':position_by_id[int(identity)],'evaluation_id':int(identity),
                    'csrd_rank':float(x),'confidence_rank':float(y)} for identity,x,y in zip(ids,u,v))
    tau=thresholds['CSRD_QF']['target_calibration']['threshold']
    ax.axvline(tau,color='#283b50',ls='--',lw=1.3);ax.axhline(tau,color='#283b50',ls='--',lw=1.3)
    from matplotlib.patches import Rectangle
    lowx,highx=ax.get_xlim();lowy,highy=ax.get_ylim()
    ax.add_patch(Rectangle((lowx,lowy),max(tau-lowx,0),max(tau-lowy,0),facecolor='#259b96',alpha=.07,zorder=-1,label='不触发检测区域'))
    if highx-lowx>5:
        ax.set_xscale('symlog',linthresh=1)
    if highy-lowy>5:
        ax.set_yscale('symlog',linthresh=1)
    ax.set(xlabel='原CSRD异常分数的正常分位秩',ylabel='参照类别支持异常的正常分位秩',title=f'两个分支均未越阈值时接受 / τ={tau:.3f}')
    ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
    savefig(fig,figures/'fusion_score_plane.png')
    export_csv(directory/'fusion_score_plane.csv',records)


def report_fusion(config,directory,methods,data,device):
    setup()
    figures=directory/'figures';figures.mkdir(exist_ok=True)
    colors={'CSRD':'#259b96','RA_Confidence':'#b76780','CSRD_QF':'#245a92'}
    tables={name:load_json(directory/f'{name}_metrics.json') for name in ['standard','adaptive','natural_change','cost']}
    for name,rows in tables.items():
        export_csv(directory/f'{name}_metrics.csv',rows)
    saved=torch.load(directory/'normal_scores.pt',map_location='cpu',weights_only=False)
    normal,thresholds=saved['scores'],saved['thresholds']
    manifest=load_json(directory/'data_manifest.json')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,attack in zip(axes,['autoattack_4px','autoattack_8px','sraw']):
        scored=torch.load(directory/'scores'/f'{attack}.pt',map_location='cpu',weights_only=False)
        for name,color in colors.items():
            c=normal[name]['evaluation']['scores'].numpy();a=scored[name]['scores'].numpy()
            labels=np.r_[np.zeros(len(c)),np.ones(len(a))]
            fpr,tpr,_=roc_curve(labels,np.r_[c,a]);auc=roc_auc_score(labels,np.r_[c,a])
            ax.plot(fpr,tpr,color=color,label=f'{name}: {auc:.3f}')
        ax.plot([0,1],[0,1],'--',color='.7');ax.legend(fontsize=7)
        ax.set(title=attack,xlabel='FPR',ylabel='TPR');ax.grid(alpha=.2)
    savefig(fig,figures/'fusion_roc.png')
    fusion_component_plot(directory,methods,normal,thresholds,device,figures)
    failure_visualization(config,directory,methods,data,device,normal,thresholds,figures,name='CSRD_QF')
    lines=['# CSRD正常分位秩融合探索','',
           'CSRD_QF保留原CSRD特征参考库，另加入鲁棒参照模型对主分类器预测类别的负对数概率。两个分数分别用正常图拟合连续分段线性的分位秩映射，再取最大值；两端线性外推，避免裁剪后的零梯度。该数值在尾部可超出[0,1]，不当作严格概率。',
           '',f'原486张15°正常校准图固定细分为{manifest["counts"]["normalization_fit"]}张分数映射拟合和{manifest["counts"]["target_calibration"]}张阈值校准，两者及1939张评价图均不重叠。三个对照统一使用后一部分设阈值，不与原486张设阈值的表格混用。结构和融合规则预先固定，未使用评价攻击选择权重。',
           '', 'CSRD及RA_Confidence是同条件控制；主分类器始终不变，新增参照模型成本计入。source_calibration行使用已由15°正常图拟合的映射，不表示无目标域信息的直接迁移。',
           '', '## 标准攻击','']
    lines.append(write_table(['方法','攻击','AUROC全部','AUROC成功口径','TPR@FPR≤5%成功','固定阈值成功TPR','正常FPR'],
                 [[r['method'],r['attack'],fmt(r['auroc_all']),fmt(r['auroc_clean_correct_vs_successful']),
                   fmt(r['tpr_at_empirical_fpr5_successful'],True),fmt(r['tpr_successful'],True),fmt(r['clean_fpr_all'],True)]
                  for r in tables['standard'] if r['calibration']=='target_calibration']))
    lines += ['', '![ROC](figures/fusion_roc.png)','','## 完整流程自适应攻击','']
    rows=[r for r in tables['adaptive'] if r['calibration']=='target_calibration']
    lines.append(write_table(['方法','样本数','联合绕过率','AUROC全部','成功攻击检出率'],
                 [[r['method'],r['n'],fmt(r['joint_bypass_clean_correct'],True),fmt(r['auroc_all']),fmt(r['tpr_successful'],True)] for r in rows]))
    raw_path=directory/'adaptive_raw_constraint_union_metrics.json'
    if raw_path.is_file():
        raw=load_json(raw_path)
        lines += ['',f'**加强核验：**额外针对原未绕过的{raw["initially_unresolved"]}张，逐个尝试9个错误类别的目标分支，同时优化两项原始接受约束；每步仍按真实argmax与实际融合分数验收。与基础攻击取并集后，联合绕过率为{fmt(raw["joint_bypass_clean_correct"],True)}，AUROC为{fmt(raw["auroc_all"])}。探测器、映射和阈值均未改变。']
    lines += ['', 'QP使用收敛解的envelope梯度；秩映射使用实际插值梯度，低分和高分尾部梯度均已通过有限差分检查。每种方法攻击自己的分数与阈值，并保存float32见证。','', '## 成本','']
    lines += ['', '![两个证据与接受区域](figures/fusion_score_plane.png)',
              '', '阴影表示两个实际分支分数均未越过阈值的区域；落入其中的错误分类自适应样本会漏检。图含全部输出，联合绕过率仍只以原本分类正确的241张为分母。映射保留线性尾部，不将图中数值裁剪为概率。点坐标保存在fusion_score_plane.csv。', '']
    lines.append(write_table(['方法','中位耗时 / ms每图','P95 / ms','额外常驻张量 / MiB'],
                 [[r['method'],f'{r["median_ms"]:.3f}',f'{r["p95_ms"]:.3f}',f'{r["extra_persistent_tensor_bytes"]/2**20:.3f}'] for r in tables['cost']]))
    if (figures/'failure_examples.png').is_file():
        lines += ['', '![失败样本](figures/failure_examples.png)',
                  '', '图中柱状值仅是原CSRD分支的逐层残差；图题S为融合后分数，另含参照概率分支，不能只由柱高读出。误报对照为最高权重训练参考，漏检对照为原图。']
    lines += ['', '正常变化见natural_change_metrics.csv。本报告为固定单次探索结果，未将其称为多种子验证或鲁棒性证书。']
    (directory/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
