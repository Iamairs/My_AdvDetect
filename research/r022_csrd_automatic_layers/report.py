"""Verify the frozen selection and compare it with cached evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata,spearmanr
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/r018_aspect_reference'))
from layer_evidence import CASES,MODELS,bootstrap,read

NAME = dict(zip(MODELS,('ResNet18','MobileNetV1','ViT-Tiny/16'),strict=True))
METHOD = dict(runner_up='第二候选错类',hardest_wrong='最易拟合错类',all_wrong='全部错类',
              linear_probe='线性分类探针',normal_entropy='正常分数低熵',
              fixed234='固定第 2+3+4 层',fixed3='固定第 3 层',random='均匀随机期望',
              attack_dev='用缓存开发集选层',evaluation_oracle='评价集上界')
PROXY = ('runner_up','hardest_wrong','all_wrong','linear_probe','normal_entropy')


def rows(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def write(path,items):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def auc(a,b):
    n,m = len(a),len(b)
    pos = rankdata(np.r_[a,b])[n:]
    return (pos.sum()-m*(m+1)/2)/(n*m)


def cutoff(a,rate):
    return np.sort(a)[-1-int(len(a)*rate)]


def verify(out,cfg,split,primary,development,evaluation):
    normal_csv = out/'normal_choices.csv'
    lock = read(out/'normal_selection_locked.json')
    assert lock['attack_inputs_opened']==0
    assert lock['normal_choices_sha256']==hashlib.sha256(normal_csv.read_bytes()).hexdigest()
    assert read(out/'verification.json')['normal_lock_sha256']==hashlib.sha256((out/'normal_selection_locked.json').read_bytes()).hexdigest()
    assert {(x['model'],x['width'],x['method'],x['key']) for x in lock['primary']} == {
        (x['model'],int(x['width']),x['method'],x['key']) for x in primary}
    dev,cal,ev = [np.asarray(split[k]) for k in ('development','calibration','evaluation')]
    norm_rows,eval_rows = 0,0
    for model in MODELS:
        with np.load(out/f'{model}_normal_selection.npz',allow_pickle=False) as z:
            assert np.array_equal(dev,z['ids'])
            truth = z['labels']
            scores = z['logits']
            order = np.argsort(-scores,axis=1,kind='stable')
            ix = np.arange(len(dev))
            good = truth==order[:,0]
            mask = np.arange(scores.shape[1])!=truth[good,None]
            for r in [x for x in development if x['model']==model and x['fraction']=='1']:
                cube = z[f"score__{r['key']}"]
                clean = cube[ix,order[:,0]]
                all_others = cube[good][mask].reshape(good.sum(),-1)
                proxies = dict(runner_up=cube[ix,order[:,1]][good],
                               hardest_wrong=all_others.min(1),all_wrong=all_others.flatten())
                for name,val in proxies.items():
                    assert np.isclose(int(np.count_nonzero(val>cutoff(clean,cfg['target_fpr'])))/len(val),
                                      float(r[f'{name}_reject']))
                    assert np.isclose(auc(clean,val),float(r[f'{name}_auc']))
                assert np.isclose(np.mean(z[f"probe__{r['key']}"]==truth),float(r['probe_accuracy']))
                norm_rows += 1
        with np.load(out/f'{model}_cached_evaluation.npz',allow_pickle=False) as z:
            truth,pred = z['labels'][ev],z['predictions'][:,ev]
            for r in [x for x in evaluation if x['model']==model]:
                i = CASES.index(r['condition'])+1
                score = z[r['key']]
                normal,altered = score[0,len(dev)+len(cal):],score[i,len(dev)+len(cal):]
                successful = altered[(pred[0]==truth)&(pred[i]!=truth)]
                assert len(successful)==int(r['n_success'])
                assert np.isclose(auc(normal,successful),float(r['auroc']))
                assert np.isclose(auc(normal,altered),float(r['auroc_all']))
                raw = score[0,len(dev):len(dev)+len(cal)]
                frozen = np.sort(raw)[int(np.ceil((len(raw)+1)*(1-cfg['target_fpr'])))-1]
                for prefix,cut in (('matched',cutoff(normal,cfg['target_fpr'])),('frozen',frozen)):
                    assert np.count_nonzero(normal>cut)==int(r[f'{prefix}_fp'])
                    assert np.count_nonzero(successful>cut)==int(r[f'{prefix}_hit'])
                eval_rows += 1
    assert eval_rows==len(evaluation)
    result = dict(status='passed',full_normal_proxy_rows=norm_rows,held_out_metric_rows=eval_rows)
    (out/'independent_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def replay_runner_up(out,cfg,model,saved_pred):
    import torch
    from torch.utils.data import DataLoader
    snapshot = ROOT/cfg['source_snapshot']
    sys.path[:0] = [str(snapshot),str(snapshot/'src')]
    from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import sha256_file

    checkpoint = ROOT/cfg['weights']/cfg['checkpoints'][model]
    audit = read(out/'verification.json')['models'][model]
    if sha256_file(checkpoint) != audit['checkpoint_sha256']:
        raise ValueError('Runner-up replay checkpoint differs')
    data = ROOT/cfg['dataset']
    payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
    validate_classifier_dataset(payload,data)
    device = torch.device(cfg['device'])
    classifier = MstarClassifier(payload).to(device).eval()
    torch.set_num_threads(4)
    with torch.inference_mode():
        logits = np.concatenate([classifier(x.to(device)).cpu().numpy()
                                 for x,_,_ in DataLoader(MstarImages(data/'test'),batch_size=cfg['batch_size'])])
    order = np.argsort(-logits,axis=1,kind='stable')
    if not np.array_equal(order[:,0],saved_pred):
        raise ValueError('Runner-up replay predictions differ')
    np.save(out/f'{model}_runner_up.npy',order[:,1],allow_pickle=False)
    return order[:,1]


def compare(out,cfg,split,choices,development,evaluation,attack_dev):
    primary = [r for r in choices if r['fraction']=='1']
    retained = {(r['model'],int(r['width']),r['method']):r['key'] for r in primary}
    truth = {(r['model'],r['key'],r['condition']):r for r in evaluation}
    dev_truth = {(r['model'],r['key'],r['condition']):r for r in attack_dev}
    indices = {(r['model'],r['key']):r for r in development if r['fraction']=='1'}
    dev,cal,ev = [np.asarray(split[k]) for k in ('development','calibration','evaluation')]
    start = len(dev)+len(cal)
    method_rows,correlations,sizes,overlaps,paired,runner_match = [],[],[],[],[],[]

    def get(model,key,metric):
        t = [truth[model,key,case] for case in CASES]
        if metric in ('matched_tpr','frozen_tpr'):
            k = metric.split('_')[0]
            return float(np.mean([int(r[f'{k}_hit'])/int(r['n_success']) for r in t]))
        return float(np.mean([float(r[metric]) for r in t]))

    for model in MODELS:
        with np.load(out/f'{model}_cached_evaluation.npz',allow_pickle=False) as z:
            scenes,labels,pred = z['scenes'][ev],z['labels'][ev],z['predictions'][:,ev]
            runner_path = out/f'{model}_runner_up.npy'
            runner_all = (z['runner_up'] if 'runner_up' in z.files else
                          np.load(runner_path,allow_pickle=False) if runner_path.is_file() else
                          replay_runner_up(out,cfg,model,z['predictions'][0]))
            with np.load(out/f'{model}_normal_selection.npz',allow_pickle=False) as clean:
                assert np.array_equal(runner_all[dev],np.argsort(-clean['logits'],axis=1,kind='stable')[:,1])
            runner = runner_all[ev]
            for width in cfg['candidate_widths']:
                keys = [k for m,k in indices if m==model and k.endswith(f'/{width}')]
                selected = {method:retained[model,width,method] for method in PROXY}
                selected['fixed234'] = f'234/{width}'
                selected['fixed3'] = f'3/{width}'
                selected['attack_dev'] = min(keys,key=lambda k:(
                    -np.mean([float(dev_truth[model,k,c]['tpr']) for c in CASES]),
                    -np.mean([float(dev_truth[model,k,c]['auroc']) for c in CASES]),k))
                selected['evaluation_oracle'] = min(keys,key=lambda k:(-get(model,k,'matched_tpr'),k))
                for method,k in selected.items():
                    r = truth[model,k,CASES[0]]
                    method_rows.append(dict(model=model,width=width,method=method,key=k,
                                            matched_tpr=get(model,k,'matched_tpr'),frozen_tpr=get(model,k,'frozen_tpr'),
                                            auroc=get(model,k,'auroc'),auroc_all=get(model,k,'auroc_all'),
                                            frozen_fp=int(r['frozen_fp']),range_low='',range_high=''))
                    if method not in PROXY:
                        continue
                    for baseline in ('fixed234','fixed3','attack_dev'):
                        b = selected[baseline]
                        for i,case in enumerate(CASES,1):
                            mask = (pred[0]==labels)&(pred[i]!=labels)
                            candidate_flag = z[k][i,start:][mask]>float(truth[model,k,case]['matched_threshold'])
                            base_flag = z[b][i,start:][mask]>float(truth[model,b,case]['matched_threshold'])
                            d = candidate_flag.astype(float)-base_flag
                            lo,hi = bootstrap(d,scenes[mask],cfg['bootstrap_repeats'],cfg['seed'])
                            paired.append(dict(model=model,width=width,method=method,key=k,baseline=baseline,
                                               baseline_key=b,condition=case,n=len(d),
                                               gained=int((candidate_flag&~base_flag).sum()),
                                               lost=int((base_flag&~candidate_flag).sum()),tpr_delta=float(d.mean()),
                                               ci_low=lo,ci_high=hi))
                all_values = [get(model,k,'matched_tpr') for k in keys]
                method_rows.append(dict(model=model,width=width,method='random',key='',
                                        matched_tpr=np.mean(all_values),frozen_tpr=np.mean([get(model,k,'frozen_tpr') for k in keys]),
                                        auroc=np.mean([get(model,k,'auroc') for k in keys]),
                                        auroc_all=np.mean([get(model,k,'auroc_all') for k in keys]),
                                        frozen_fp=np.mean([int(truth[model,k,CASES[0]]['frozen_fp']) for k in keys]),
                                        range_low=np.min(all_values),range_high=np.max(all_values)))
                for method in PROXY:
                    score_field = (f'{method}_reject' if method in ('runner_up','hardest_wrong','all_wrong')
                                   else 'probe_accuracy' if method=='linear_probe' else 'normal_entropy')
                    scale = -1 if method=='normal_entropy' else 1
                    proxy_vals = [scale*float(indices[model,k][score_field]) for k in keys]
                    if method in ('runner_up','hardest_wrong','all_wrong'):
                        # Preserve the same lexicographic tie break as the deployed selector.
                        proxy_vals = rankdata(proxy_vals,method='dense')+np.array(
                            [float(indices[model,k][f'{method}_auc']) for k in keys])*.5
                    for metric in ('matched_tpr','auroc'):
                        actual_vals = [get(model,k,metric) for k in keys]
                        corr = float(spearmanr(proxy_vals,actual_vals).statistic) if len(set(proxy_vals))>1 else np.nan
                        correlations.append(dict(model=model,width=width,method=method,n=len(keys),
                                                 evaluation_metric=metric,spearman=corr))
                    for frac in cfg['subset_fractions']:
                        sample_results = [r for r in choices if (r['model'],int(r['width']),r['method'],float(r['fraction']))
                                          ==(model,width,method,float(frac))]
                        values = [get(model,r['key'],'matched_tpr') for r in sample_results]
                        sizes.append(dict(model=model,width=width,method=method,fraction=frac,
                                          n_min=min(int(r['n']) for r in sample_results),
                                          n_median=np.median([int(r['n']) for r in sample_results]),
                                          n_max=max(int(r['n']) for r in sample_results),trials=len(sample_results),
                                          repeat_full=sum(r['key']==selected[method] for r in sample_results),
                                          distinct_layers=len({r['key'] for r in sample_results}),
                                          tpr_min=np.min(values),tpr_mean=np.mean(values),tpr_max=np.max(values)))
            for i,case in enumerate(CASES,1):
                mistaken = (pred[0]==labels)&(pred[i]!=labels)
                overlap = mistaken&(pred[i]==runner)
                overlaps.append(dict(model=model,condition=case,n_success=int(mistaken.sum()),
                                     changed_to_clean_runner=int(overlap.sum()),
                                     rate=float(overlap.sum()/mistaken.sum())))
                for width in cfg['candidate_widths']:
                    for group,mask in (('same_runner',overlap),('other_class',mistaken&~overlap)):
                        if not mask.any():
                            continue
                        k,b = retained[model,width,'runner_up'],f'3/{width}'
                        a_flag = z[k][i,start:][mask]>float(truth[model,k,case]['matched_threshold'])
                        b_flag = z[b][i,start:][mask]>float(truth[model,b,case]['matched_threshold'])
                        delta = a_flag.astype(float)-b_flag
                        lo,hi = bootstrap(delta,scenes[mask],cfg['bootstrap_repeats'],cfg['seed'])
                        runner_match.append(dict(model=model,width=width,condition=case,group=group,n=int(mask.sum()),
                                                 selector_key=k,baseline_key=b,selector_hit=int(a_flag.sum()),
                                                 baseline_hit=int(b_flag.sum()),tpr_delta=float(delta.mean()),
                                                 ci_low=lo,ci_high=hi))
    for k,v in (('method_comparison',method_rows),('transfer_rank',correlations),('sample_size',sizes),
                ('runner_up_overlap',overlaps),('runner_up_subgroups',runner_match),('paired',paired)):
        write(out/f'{k}.csv',v)
    return method_rows,correlations,sizes,overlaps,paired,runner_match


def build_report(out,cfg,split,counts,results):
    comparison,rank,sizes,overlaps,paired,runner_match = results
    def at(model,width,method):
        return next(x for x in comparison if (x['model'],x['width'],x['method'])==(model,width,method))
    bank_note = ('固定同一批参考图身份' if cfg.get('reference_bank_mode','fixed_original')=='fixed_original'
                 else '每套候选层使用本组合的训练特征离线选择每类 64 张真实参考图，各层内部保持身份对齐')
    width_note = ' 或 '.join(map(str,cfg['candidate_widths']))
    lines = [
        '# CSRD 只用正常原图自动选层','',
        f"训练参考库沿用原版的每类 64 张。正常选层 {len(split['development'])} 张、阈值校准 {len(split['calibration'])} 张、"
        f"评价 {len(split['evaluation'])} 张，三个部分按场景互斥。所有模型的正常选择写入冻结文件后才打开缓存。"
        f'{bank_note}，单层与多层均按 {width_note} 总特征维度比较，特征维度不足的单层不参与该预算。'
        '复用此前的 MSTAR 评价场景，结果定位为同数据探索复评。','',
        '## 自动选层的实际检出率',
        '',
        '同误报率指在 1,940 张正常评价图上都误报 97 张。每项数据是四组缓存条件的 TPR 描述性均值。'
        '随机基线是对该宽度所有允许的候选组合等概率取平均；评价集上界为事后得到的最高均值。','',
        '| 分类器 | 维数 | 第二候选 | 最易拟合错类 | 全部错类 | 线性探针 | 低熵 | 固定 L234 | 固定 L3 | 随机均值 | 缓存开发集 | 评价上界 |',
        '|---|---:|---|---|---|---|---|---:|---:|---:|---|---|',
    ]
    order = ('runner_up','hardest_wrong','all_wrong','linear_probe','normal_entropy','fixed234','fixed3','random','attack_dev','evaluation_oracle')
    for model in MODELS:
        for width in cfg['candidate_widths']:
            cells = []
            for method in order:
                row = at(model,width,method)
                tpr = f"{row['matched_tpr']:.1%}"
                cells.append(tpr if method in ('fixed234','fixed3','random') else f"L{row['key'].split('/')[0]} · {tpr}")
            lines.append(f"| {NAME[model]} | {width} | "+" | ".join(cells)+" |")
    lines += ['', '## 代理分数能否预测真实表现','',
              '这里比较所有候选层组合在开发正常图上的排序，和它们在缓存评价集上的 TPR 排序。'
              '第二候选错类、最易拟合错类和全部错类都用正常原图计算，并用代理 AUROC 打破同分。', '',
              '| 分类器 | 维数 | 第二候选 | 最易拟合错类 | 全部错类 | 线性探针 | 低熵 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for width in cfg['candidate_widths']:
            cel = [next(r['spearman'] for r in rank if (r['model'],r['width'],r['method'],r['evaluation_metric'])
                        ==(model,width,k,'matched_tpr')) for k in PROXY]
            lines.append(f"| {NAME[model]} | {width} | "+" | ".join(f'{v:+.2f}' for v in cel)+" |")
    lines += ['', '同一原图的第二候选与扰动后预测类别确实重合的比例记录在下表。其分母为原图判对、缓存图判错的样本。', '',
              '| 分类器 | PGD 4/255 | PGD 8/255 | AutoAttack 4/255 | AutoAttack 8/255 |',
              '|---|---:|---:|---:|---:|']
    for model in MODELS:
        line = [next(r['rate'] for r in overlaps if (r['model'],r['condition'])==(model,c)) for c in CASES]
        lines.append(f"| {NAME[model]} | "+" | ".join(f'{x:.1%}' for x in line)+" |")
    lines += ['', '以下把已错判样本分组，用同一报警线比较“第二候选自动选层”与固定 L3。'
              '报警线依然对应正常图 97 张误报，同一方法不因错类是否命中第二候选而另定阈值。表内是四个缓存条件的平均 TPR 差。','',
              '| 分类器 | 维数 | 错到原图第二候选 | 错到其它类别 |',
              '|---|---:|---:|---:|']
    for model in MODELS:
        for width in cfg['candidate_widths']:
            val = [np.mean([r['tpr_delta'] for r in runner_match if (r['model'],r['width'],r['group'])
                            ==(model,width,group)]) for group in ('same_runner','other_class')]
            lines.append(f"| {NAME[model]} | {width} | {100*val[0]:+.2f} 个百分点 | {100*val[1]:+.2f} 个百分点 |")
    lines += ['', '## 少量正常图对选层的影响','',
              f"每个比例按整场景抽样五次。下表展示第二候选规则的 {cfg['candidate_widths'][0]} 维结果。"
              '完整文件也记录其余四种规则。', '',
              '| 分类器 | 使用比例 | 实际图数中位数 | 复现完整开发集选层 | 评价 TPR 范围 |',
              '|---|---:|---:|---:|---:|']
    for r in sizes:
        if (r['width'],r['method'])==(cfg['candidate_widths'][0],'runner_up'):
            lines.append(f"| {NAME[r['model']]} | {r['fraction']:.0%} | {r['n_median']:.0f} | "
                         f"{r['repeat_full']} / {r['trials']} | {r['tpr_min']:.1%}–{r['tpr_max']:.1%} |")
    lines += ['', '## 冻结阈值部署对照','',
              '下表每格为独立正常校准阈值的实际误报数 / 四条件的平均 TPR。各方法误报数有差异。', '',
              '| 分类器 | 维数 | 固定 L234 | 第二候选 | 最易拟合错类 | 全部错类 |',
              '|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for width in cfg['candidate_widths']:
            cells = [at(model,width,k) for k in ('fixed234','runner_up','hardest_wrong','all_wrong')]
            lines.append(f"| {NAME[model]} | {width} | "+
                         " | ".join(f"{x['frozen_fp']:.0f} / {x['frozen_tpr']:.1%}" for x in cells)+" |")
    lines += ['', '![候选方法表现](selector_comparison.png)','',
              f"独立核对 {counts['full_normal_proxy_rows']} 条完整正常选层统计、"
              f"{counts['held_out_metric_rows']} 条评价指标，以及正常选择锁的哈希。",'',
              '- [正常开发阶段的候选得分](normal_development.csv)',
              '- [全部选择与选层锁](normal_selection_locked.json)',
              '- [方法结果及平均 AUROC](method_comparison.csv)',
              '- [逐攻击条件评价](evaluation.csv)',
              '- [性能排序相关性](transfer_rank.csv)',
              '- [是否错到第二候选的分组结果](runner_up_subgroups.csv)',
              '- [选层样本量与稳定性](sample_size.csv)',
              '- [配对检出增减与场景区间](paired.csv)',
              '- [核验记录](independent_check.json)','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def plot(out, cfg, results):
    comparison = results[0]
    keys = ('fixed234','runner_up','hardest_wrong','all_wrong','linear_probe','normal_entropy','attack_dev','evaluation_oracle')
    labels = ('Fixed 234','Runner-up','Hardest','All wrong','Linear probe','Low entropy','Cache dev','Eval ceiling')
    fig,axes = plt.subplots(1,len(cfg['candidate_widths']),figsize=(5.4*len(cfg['candidate_widths']),4.1),
                           sharey=True,squeeze=False)
    axes = axes[0]
    colors = ('#187784','#b8653e','#7861a8')
    for width,ax in zip(cfg['candidate_widths'],axes,strict=True):
        for model,color in zip(MODELS,colors,strict=True):
            r = {x['method']: x['matched_tpr']*100 for x in comparison if (x['model'],x['width'])==(model,width)}
            ax.plot(range(len(keys)),[r[k] for k in keys], 'o-',label=NAME[model],color=color)
        ax.set_title(f'{width} total feature dimensions')
        ax.set_xticks(range(len(keys)),labels,rotation=30,ha='right',fontsize=8)
        ax.grid(axis='y',color='#e7e7e7')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean detection rate at 5% FPR (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncols=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.90))
    fig.savefig(out/'selector_comparison.png',dpi=185,facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out = parser.parse_args().run
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    split = read(out/'split.json')
    choices,dev,evaluation,attack_dev = [rows(out/f'{k}.csv') for k in (
        'normal_choices','normal_development','evaluation','attack_development_ceiling')]
    counts = verify(out,cfg,split,[r for r in choices if r['fraction']=='1'],dev,evaluation)
    results = compare(out,cfg,split,choices,dev,evaluation,attack_dev)
    build_report(out,cfg,split,counts,results)
    plot(out,cfg,results)
    print(counts,flush=True)


if __name__=='__main__':
    main()
