from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import argparse
import csv
import json
import os
import re
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from advdetect.utils.artifacts import save_json,sha256_file
from advdetect.utils.config import resolve_path,load_config


LABELS={
 'zero_author':'原零位移对照','zero_aligned':'对齐零位移对照','author_default':'作者默认SRAW',
 'sraw_author_grid':'小预算/作者网格','sraw_aligned':'小预算/对齐网格',
 'sraw_steps10':'对齐/10步','sraw_steps100':'对齐/100步','sraw_step_large':'对齐/大步长',
 'sraw_budget_small':'对齐/更小预算','sraw_budget_large':'对齐/较大预算',
 'sraw_background_large':'对齐/扩大外围预算','sraw_center_large':'对齐/扩大中心预算',
 'smgaa_base':'SMGAA统一基准','smgaa_energy':'SMGAA能量初始化',
 'smgaa_gain_half':'SMGAA响应×0.5','smgaa_gain_quarter':'SMGAA响应×0.25',
 'smgaa_population100':'SMGAA种群100','smgaa_steps90':'SMGAA90轮','smgaa_scatterer1':'SMGAA单散射体'}


def load(run):
    verification=json.loads((run/'independent_verification.json').read_text(encoding='utf-8'))
    assert verification['status']=='passed'
    return json.loads((run/'summary.json').read_text(encoding='utf-8')),load_config(run/'config.yaml'),verification


def pairs(run,summary):
    comparisons=[('sraw_author_grid','sraw_aligned','只改变TPS查询网格'),
                 ('sraw_aligned','sraw_budget_small','缩小中心与外围预算'),
                 ('sraw_aligned','sraw_budget_large','扩大中心与外围预算'),
                 ('sraw_aligned','sraw_steps10','40步改10步'),('sraw_aligned','sraw_steps100','40步改100步'),
                 ('sraw_aligned','sraw_step_large','增大步长'),
                 ('sraw_aligned','sraw_background_large','只扩大外围预算'),
                 ('sraw_aligned','sraw_center_large','只扩大中心预算'),
                 ('smgaa_base','smgaa_energy','只改变初始化池'),
                 ('smgaa_base','smgaa_gain_half','只改变响应增益'),
                 ('smgaa_base','smgaa_gain_quarter','只改变响应增益'),
                 ('smgaa_base','smgaa_population100','只改变种群规模'),
                 ('smgaa_base','smgaa_steps90','只改变最大轮数'),
                 ('smgaa_base','smgaa_scatterer1','只改变散射体数')]
    rows=[]
    for base,variant,description in comparisons:
        if base not in summary or variant not in summary:continue
        a=torch.load(run/f'{base}.pt',map_location='cpu',weights_only=False)
        b=torch.load(run/f'{variant}.pt',map_location='cpu',weights_only=False)
        assert a['ids']==b['ids']
        assert [r['seed'] for r in a['per_sample']]==[r['seed'] for r in b['per_sample']]
        first=np.array([r['attack_success'] for r in a['per_sample']]);second=np.array([r['attack_success'] for r in b['per_sample']])
        rows.append({'base':base,'variant':variant,'change':description,'new_successes':int((~first&second).sum()),
                     'lost_successes':int((first&~second).sum()),
                     'delta_asr_percentage_points':100*(summary[variant]['asr_clean_correct']-summary[base]['asr_clean_correct']),
                     'delta_ssim':summary[variant]['ssim_mean']-summary[base]['ssim_mean']})
    save_json(run/'paired_comparisons.json',rows)
    return rows


def table(summary):
    rows=['| 配置 | 成功数/正常正确图 | ASR或正常对照误分类率 | PSNR/dB | SSIM |',
          '|---|---:|---:|---:|---:|']
    for name,r in summary.items():
        rows.append('| {} (`{}`) | {}/{} | {:.2%} | {:.2f} | {:.4f} |'.format(
            LABELS[name],name,r['successful_attacks'],r['clean_correct'],r['asr_clean_correct'],r['psnr_mean_finite_db'],r['ssim_mean']))
    return rows


def figures(run,summary):
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    names=list(summary);x=np.arange(len(names))
    fig,axes=plt.subplots(2,1,figsize=(14,9),sharex=True)
    colors=['#999999' if summary[n]['kind']=='control' else '#bd7b46' if n.startswith('smgaa') else '#3982a0' for n in names]
    axes[0].bar(x,[summary[n]['asr_clean_correct']*100 for n in names],color=colors)
    axes[0].set_ylabel('ASR / 正常对照误分类率（%）');axes[0].set_ylim(0,105)
    axes[1].bar(x,[summary[n]['ssim_mean'] for n in names],color=colors)
    axes[1].set_ylabel('平均SSIM');axes[1].set_ylim(0,1.05)
    axes[1].set_xticks(x,[LABELS[n] for n in names],rotation=45,ha='right',fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('固定样本、固定模型：参数对照（灰色为正常重采样对照）')
    fig.tight_layout();fig.savefig(run/'sensitivity_summary.png',dpi=160,facecolor='white');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.5))
    plotted=0
    for n,r in summary.items():
        if r['kind']=='control':continue
        ax.scatter(r['ssim_mean'],r['asr_clean_correct']*100,s=80,
                   marker='s' if n.startswith('smgaa') else 'o',color=plt.get_cmap('tab10')(plotted%10),
                   edgecolor='black',linewidth=.4,label=LABELS[n])
        plotted+=1
    ax.set(xlabel='平均SSIM（全部输出）',ylabel='ASR（%）',xlim=(0,1.12),ylim=(0,105))
    ax.grid(alpha=.2);ax.set_title('不同威胁约束分别解释；不能视为同预算攻击排名')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8,frameon=False)
    fig.tight_layout();fig.savefig(run/'asr_ssim.png',dpi=160,facecolor='white');plt.close(fig)
    clean=torch.load(run/'clean.pt',map_location='cpu',weights_only=False)
    names=[n for n in ['zero_author','zero_aligned','author_default','sraw_aligned','sraw_budget_small','sraw_budget_large','smgaa_base','smgaa_energy','smgaa_gain_half'] if n in summary]
    # First initially correct image in each of three fixed classes, no attack outcome filtering.
    binding=json.loads((run/'binding.json').read_text(encoding='utf-8'))
    selection=[]
    for cls in ['2S1','BRDM2','T62']:
        label=binding['classes'].index(cls)
        pool=[k for k,y in enumerate(clean['labels']) if int(y)==label and int(clean['logits'][k].argmax())==label]
        if pool:selection.append(pool[0])
    loaded={n:torch.load(run/f'{n}.pt',map_location='cpu',weights_only=False) for n in names}
    fig,axes=plt.subplots(len(selection),len(names)+1,figsize=(2*(len(names)+1),2.3*len(selection)),squeeze=False)
    for row,k in enumerate(selection):
        for col,n in enumerate(['clean']+names):
            image=clean['images'][k] if n=='clean' else loaded[n]['images'][k]
            pred=int(clean['logits'][k].argmax()) if n=='clean' else loaded[n]['per_sample'][k]['adversarial_prediction']
            axes[row,col].imshow(image.squeeze(),cmap='gray',vmin=0,vmax=1)
            axes[row,col].set_title(n+'\n预测 '+binding['classes'][pred],fontsize=7);axes[row,col].axis('off')
    fig.tight_layout();fig.savefig(run/'sensitivity_examples.png',dpi=160,facecolor='white');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--screen',required=True);p.add_argument('--confirmation',required=True)
    args=p.parse_args();screen,confirm=resolve_path(args.screen),resolve_path(args.confirmation)
    ss,sc,sv=load(screen);cs,cc,cv=load(confirm)
    assert sc['dataset']['split']=='val' and cc['dataset']['split']=='test'
    assert cc['screen_run']==screen.relative_to(ROOT).as_posix()
    for run,summary in [(screen,ss),(confirm,cs)]:
        figures(run,summary)
        rows=[{'method':n,**r} for n,r in summary.items()]
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (run/'results.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
        class_rows=[]
        for name in summary:
            cache=torch.load(run/f'{name}.pt',map_location='cpu',weights_only=False)
            for cls in sorted({r['class'] for r in cache['per_sample']}):
                selected=[r for r in cache['per_sample'] if r['class']==cls]
                denominator=sum(r['clean_correct'] for r in selected)
                numerator=sum(r['attack_success'] for r in selected)
                class_rows.append({'method':name,'class':cls,'samples':len(selected),'clean_correct':denominator,
                                   'successful_attacks_or_control_errors':numerator,'rate':numerator/denominator if denominator else None})
        with (run/'per_class.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(class_rows[0]));writer.writeheader();writer.writerows(class_rows)
    sp,cp=pairs(screen,ss),pairs(confirm,cs)
    historical=resolve_path(cc['cohort_run'])
    hs=json.loads((historical/'summary.json').read_text(encoding='utf-8'))
    historical_binding=json.loads((historical/'binding.json').read_text(encoding='utf-8'))
    for relative,digest in historical_binding['source_hashes'].items():
        assert sha256_file(ROOT/relative)==digest,relative
    if 'smgaa_energy' in cs and 'smgaa_base' not in cs:
        base=torch.load(historical/'SMGAA3.pt',map_location='cpu',weights_only=False)
        variant=torch.load(confirm/'smgaa_energy.pt',map_location='cpu',weights_only=False)
        assert base['ids']==variant['ids']
        for key in ['scatterers','population','microbatch','steps','suppression','stop_true_probability','render_crop_size']:
            assert base['method'][key]==variant['method'][key],key
        assert variant['method']['gain']==1.
        assert [r['seed'] for r in base['per_sample']]==[r['seed'] for r in variant['per_sample']]
        a=np.array([r['attack_success'] for r in base['per_sample']]);b=np.array([r['attack_success'] for r in variant['per_sample']])
        cross={'base':'previous_SMGAA3','variant':'smgaa_energy','change':'种群100/90轮固定，只改变初始化池',
               'new_successes':int((~a&b).sum()),'lost_successes':int((a&~b).sum()),
               'common_successes':int((a&b).sum()),'union_successes':int((a|b).sum()),
               'union_asr':float((a|b).sum()/hs['SMGAA3']['clean_correct']),
               'delta_asr_percentage_points':100*(cs['smgaa_energy']['asr_clean_correct']-hs['SMGAA3']['asr_clean_correct']),
               'delta_ssim':cs['smgaa_energy']['ssim_mean']-hs['SMGAA3']['ssim_mean']}
        cp.append(cross);save_json(confirm/'cross_run_smgaa_comparison.json',cross)
    report=ROOT/'docs/studies/sar_attacks/参数敏感性与改进探索_20261116.md'
    sl=Path(os.path.relpath(screen,report.parent)).as_posix();cl=Path(os.path.relpath(confirm,report.parent)).as_posix()
    text=['# SAR攻击参数敏感性与改进探索','',
          '日期：2026-11-16。本轮是当前项目内的控制变量探索，不是原论文数值复现或完整检测器自适应评价。','',
          '## 主要结果','',
          '- 完成{}组20图验证筛选及{}组100图冻结配置复查；测试图中正常正确{}张，成功率均使用相同分母。'.format(len(ss),len(cs),cs['zero_aligned']['clean_correct']),
          '- 对齐查询网格后，零位移对照误分类由{}/{}降为{}/{}。'.format(cs['zero_author']['successful_attacks'],cs['zero_author']['clean_correct'],cs['zero_aligned']['successful_attacks'],cs['zero_aligned']['clean_correct']),
          '- SRAW改动版的小/中/大控制点预算，ASR依次为{:.2%}/{:.2%}/{:.2%}，SSIM为{:.4f}/{:.4f}/{:.4f}；扩大预算增加成功率，也显著增加图像变化。'.format(cs['sraw_budget_small']['asr_clean_correct'],cs['sraw_aligned']['asr_clean_correct'],cs['sraw_budget_large']['asr_clean_correct'],cs['sraw_budget_small']['ssim_mean'],cs['sraw_aligned']['ssim_mean'],cs['sraw_budget_large']['ssim_mean']),
          '- 同一中间预算下10/40/100步成功数为{}/{}/{}，迭代收益有限。'.format(cs['sraw_steps10']['successful_attacks'],cs['sraw_aligned']['successful_attacks'],cs['sraw_steps100']['successful_attacks']),
          '- SMGAA同种群100/90轮下，均匀初始化为{}/{}，能量初始化为{}/{}；这是一轮固定样本配对结果，不宣称普遍提升。'.format(hs['SMGAA3']['successful_attacks'],hs['SMGAA3']['clean_correct'],cs['smgaa_energy']['successful_attacks'],cs['smgaa_energy']['clean_correct']),'',
          '## 协议与改动边界','',
          '- 固定平方根幅度MSTAR v3和20261109_130403 ResNet18，输入[0,1]、归一化在分类器内部；原始数据、分类器、既有作者版攻击代码保持不变。',
          '- 先在独立20张17°验证图上筛选，再冻结配置，复查既有100张15°测试图；测试样本在所有配置间一致，仍不是新的盲测。ASR仅以正常正确图为分母，PSNR/SSIM覆盖全部输出。',
          '- 同一图的各参数配置使用相同种子，不再按方法名称改变种子；种群、停止条件等变化仍会改变后续随机数消费和搜索轨迹。',
          '- SRAW变体改变查询网格为像素中心，使零位移近似恒等；同时保存历史成功样本，按“成功优先、交叉熵次之”选取输出。它与作者末轮返回策略不同，不能仍标为未经修改的SRAW。对照作者网格时使用同一保留策略。',
          '- 新SRAW默认中心/外围控制点界均为0.01归一化坐标，约0.64像素；更小界0.005约0.32像素，较大界0.03约1.92像素。这是控制点界，不是稠密位移场全局最大值，也不是Linf像素幅度。',
          '- 验证筛选的SMGAA基准为3散射体、种群32、45轮、增益1；分别单独改变候选池、增益、种群、轮数或散射体数。测试复查采用上一轮3散射体、种群100、90轮配置，只改变能量初始化；沿用上一轮每张图的实际种子，与原SMGAA3逐图配对。作者版ASCM参数及峰值约束不变。增益只乘在新增响应上，不改变原图或重新逐图归一化。',
          '- SMGAA验证筛选与测试复查的搜索预算不同，因此跨阶段初始化收益的变化不能全部归因于数据泛化；每一阶段内部的初始化比较才是相同预算。CUDA反向仍存在非确定性，同种子不保证逐比特相同。',
          '- 能量候选池由当前图像5×5局部灰度平方均值的前30%参数位置构成；176个轴向点响应及25个联合位置先校准参数x/y到图像行/列。它是无标注初始化启发式，不是物理回波能量估计、目标/阴影分割、SARBake复现或区域受限攻击，迭代位置仍遵循原约束。','',
          '## 验证集筛选','']+table(ss)
    text+=['','## 固定测试集复查','']+table(cs)
    text+=['','本轮作者默认SRAW使用新的统一种子规则，成功67/86；与前轮66/86分开保存，不改写历史结果。下述SMGAA比较则专门对齐前轮逐图种子与搜索预算。']
    r=hs['SMGAA3']
    text+=['','上一轮SMGAA-3同样本基准（种群100、90轮、均匀池）：{}/{}，ASR {:.2%}，PSNR {:.2f} dB、SSIM {:.4f}；复用已核验缓存，未重新生成或改写。'.format(r['successful_attacks'],r['clean_correct'],r['asr_clean_correct'],r['psnr_mean_finite_db'],r['ssim_mean'])]
    text+=['','## 配对变化','', '| 基准→变体 | 单项变化 | 新增成功 | 丢失成功 | ASR变化/百分点 | SSIM变化 |','|---|---|---:|---:|---:|---:|']
    for r in cp:
        text.append('| {}→{} | {} | {} | {} | {:+.2f} | {:+.4f} |'.format(r['base'],r['variant'],r['change'],r['new_successes'],r['lost_successes'],r['delta_asr_percentage_points'],r['delta_ssim']))
    text+=['','新增/丢失成功按同一图逐项统计；净成功数相同不代表攻破的是同一批图。参数变化可能引起非凸搜索差异，单次结果不保证趋势普遍成立。','',
           '## 实际观察','']
    if 'smgaa_energy' in cs and 'smgaa_base' not in cs:
        text.append('- 均匀池与能量池共同成功{}张，新增{}张、丢失{}张；两者成功并集为{}/{}，覆盖率{:.2%}。并集使用两次搜索的候选结果，计算预算增加，不是单次SMGAA的成功率，也不是检测器绕过率。'.format(cross['common_successes'],cross['new_successes'],cross['lost_successes'],cross['union_successes'],hs['SMGAA3']['clean_correct'],cross['union_asr']))
    for n in ['zero_author','zero_aligned']:
        r=cs[n];text.append('- {}：{}/{}原本正确图变错，SSIM {:.6f}。'.format(LABELS[n],r['successful_attacks'],r['clean_correct'],r['ssim_mean']))
    if 'sraw_aligned' in cs and 'sraw_steps100' in cs:
        a,b=cs['sraw_aligned'],cs['sraw_steps100']
        text.append('- 固定预算时40步/100步分别成功{}/{}张。不能把更多迭代自动等同于更强；同时报告成功样本集合及末轮丢失情况。'.format(a['successful_attacks'],b['successful_attacks']))
    losses={n:r['successful_attacks']-r['terminal_successes'] for n,r in cs.items() if 'terminal_successes' in r}
    text.append('- 历史保留相对各配置末轮的新增成功数：'+', '.join('{}={}'.format(n,v) for n,v in losses.items())+'。这只说明相应运行中的末轮回退，不能当成对原论文的统一提升。')
    text+=['','## 核验、文件与限制','',
           '- 四项新增检查覆盖零位移恒等、与作者TPS对照的前向/梯度、散射坐标/候选池及成功样本保留。',
           '- 两阶段共{}个配置—图像组合逐图核验通过，独立图像为验证20张加测试100张：核验包含原始PNG身份、源码/模型/数据绑定、作者原始ASCM/TPS重建、参数边界、种子、预测、历史选择和指标重算。'.format(sv['outputs_checked']+cv['outputs_checked']),
           '- 测试配置在测试运行开始前冻结，选择依据记录于selection.json。只有单次运行，没有进行训练种子或攻击种子的最终重复。',
           '- 没有实测回波或物理外场验证；响应叠加发生在当前预处理灰度图上。没有根据本轮结果声称检测器的AUROC或自适应鲁棒性。GPU共享时的耗时只作运行记录。',
           '- [验证筛选缓存]('+sl+'/)、[测试复查缓存]('+cl+'/)。均含浮点图像、原图ID、参数、逐类CSV、配对变化、配置、源码快照和独立核验。',
           '- 前一轮作者版结果与论文对照见[原报告](复现与论文对照_20261116.md)。','',
           '![测试集参数对照]('+cl+'/sensitivity_summary.png)','',
           '![测试集固定样例]('+cl+'/sensitivity_examples.png)','']
    report.write_text('\n'.join(text),encoding='utf-8')
    links=[v for v in re.findall(r'\]\(([^)]+)\)','\n'.join(text)) if not v.startswith('http')]
    assert all((report.parent/v).exists() for v in links)
    old=json.loads((historical/'final_validation.json').read_text(encoding='utf-8'))
    assert old['summary_sha256']==sha256_file(historical/'summary.json')
    assert old['independent_verification_sha256']==sha256_file(historical/'independent_verification.json')
    save_json(confirm/'final_validation.json',{'status':'passed','report_sha256':sha256_file(report),
             'report_builder_sha256':sha256_file(Path(__file__)),'screen_outputs_checked':sv['outputs_checked'],
             'confirmation_outputs_checked':cv['outputs_checked'],'historical_result_hashes_unchanged':True,
             'historical_attack_sources_unchanged':True,'smgaa_shared_budget_and_per_image_seeds_verified':True,
             'local_links_checked':len(links),'scope':'exploratory controlled factors; no physical or detector-adaptive claim'})
    print('REPORT='+str(report),flush=True)


if __name__=='__main__':main()
