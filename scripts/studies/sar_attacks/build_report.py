from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import argparse
import json
import csv
import os
import re
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from advdetect.utils.artifacts import save_json, sha256_file
from advdetect.utils.config import resolve_path


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run-dir', required=True)
    args = parser.parse_args(); run = resolve_path(args.run_dir)
    report = ROOT/'docs/studies/sar_attacks/复现与论文对照_20261116.md'
    run_link = Path(os.path.relpath(run, report.parent)).as_posix()
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    validation = json.loads((run/'independent_verification.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'passed'
    binding = json.loads((run/'binding.json').read_text(encoding='utf-8'))
    config = json.loads((run/'metadata.json').read_text(encoding='utf-8'))
    author = json.loads((ROOT/'outputs/sar_attack_reproduction/author_code_verification_20261116/verification.json').read_text(encoding='utf-8'))
    assert author['status'] == 'passed'
    references = {
        'SMGAA1': {'paper_resnet50_asr_percent': 50.2, 'paper_eight_model_average_asr_percent': 53.7,
                   'paper_url': 'https://arxiv.org/html/2209.04779v1', 'table': 'V'},
        'SMGAA3': {'paper_resnet50_asr_percent': 85.3, 'paper_eight_model_average_asr_percent': 87.2,
                   'paper_url': 'https://arxiv.org/html/2209.04779v1', 'table': 'V'},
        'SRAW': {'paper_resnet_column_asr_percent': 81.73, 'paper_eight_model_average_asr_percent': 78.62,
                 'paper_psnr_db': 30.09, 'paper_ssim': .5724,
                 'paper_url': 'https://arxiv.org/pdf/2601.10324', 'table': 'II/IV',
                 'repository_resnet_config': 'mstar/resnet.yaml: depth110, channels3; no verified author weights in current checkout'}
    }
    save_json(run/'paper_references.json', references)
    rows = []
    for name, metrics in summary.items():
        rows.append({'method': name, **metrics, 'is_adversarial_attack': name != 'SRAW0'})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (run/'results.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    clean = torch.load(run/'clean.pt', map_location='cpu', weights_only=False)
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    methods = ['SRAW0', 'PGD8', 'SRAW10', 'SRAW400', 'SMGAA1', 'SMGAA3']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ['#999999']+['#3b82a0']*3+['#bf7a44']*2
    x = np.arange(len(methods))
    axes[0].bar(x, [summary[m]['asr_clean_correct']*100 for m in methods], color=colors)
    axes[0].set_ylabel('正确样本转为错误的比例（%）')
    axes[1].bar(x, [summary[m]['ssim_mean'] for m in methods], color=colors)
    axes[1].set_ylabel('平均SSIM（全部生成输出）')
    for ax in axes:
        ax.set_xticks(x, methods, rotation=30); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    axes[0].set_ylim(0, 105); axes[1].set_ylim(0, 1.05)
    fig.suptitle('当前MSTAR v3 / ResNet18：SRAW0为正常重采样对照', fontsize=12)
    fig.tight_layout(); fig.savefig(run/'attack_summary.png', dpi=180, facecolor='white'); plt.close(fig)
    loaded = {name: torch.load(run/f'{name}.pt', map_location='cpu', weights_only=False) for name in methods}
    clean_correct = clean['logits'].argmax(1).eq(clean['labels'])
    zero_wrong = torch.tensor([r['adversarial_prediction'] for r in loaded['SRAW0']['per_sample']]).ne(clean['labels'])
    control_analysis = {}
    for name in ['SRAW10', 'SRAW400']:
        wrong = torch.tensor([r['adversarial_prediction'] for r in loaded[name]['per_sample']]).ne(clean['labels'])
        control_analysis[name] = {
            'clean_correct_and_zero_resampling_correct': int((clean_correct & ~zero_wrong).sum()),
            'new_errors_beyond_zero_resampling': int((clean_correct & ~zero_wrong & wrong).sum()),
            'errors_shared_with_zero_resampling': int((clean_correct & zero_wrong & wrong).sum()),
            'recovered_from_zero_resampling_errors': int((clean_correct & zero_wrong & ~wrong).sum())}
    save_json(run/'resampling_control_analysis.json', control_analysis)
    class_rows = []
    for name in methods:
        for label, cls in enumerate(binding['classes']):
            selected_rows = [r for r in loaded[name]['per_sample'] if r['label'] == label]
            denominator = sum(r['clean_correct'] for r in selected_rows)
            numerator = sum(r['attack_success'] for r in selected_rows)
            class_rows.append({'method': name, 'class': cls, 'samples': len(selected_rows),
                               'clean_correct': denominator, 'successful_attacks_or_control_errors': numerator,
                               'rate': numerator/denominator if denominator else None})
    with (run/'per_class.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0])); writer.writeheader(); writer.writerows(class_rows)
    heat = np.array([[next(r['rate'] for r in class_rows if r['method']==name and r['class']==cls)
                      for cls in binding['classes']] for name in methods], dtype=float)*100
    fig, ax = plt.subplots(figsize=(12, 5))
    h = ax.imshow(heat, cmap='YlOrRd', vmin=0, vmax=100)
    ax.set_xticks(range(len(binding['classes'])), binding['classes'], rotation=30)
    ax.set_yticks(range(len(methods)), methods)
    for i, name in enumerate(methods):
        for j, cls in enumerate(binding['classes']):
            row = next(r for r in class_rows if r['method']==name and r['class']==cls)
            ax.text(j, i, f'{row["successful_attacks_or_control_errors"]}/{row["clean_correct"]}',
                    ha='center', va='center', fontsize=8, color='white' if heat[i,j]>65 else 'black')
    ax.set_title('逐类结果：成功误分类数/正常正确图数；SRAW0为正常处理对照')
    fig.colorbar(h, ax=ax, label='比例（%）', fraction=.046); fig.tight_layout()
    fig.savefig(run/'per_class.png', dpi=180, facecolor='white'); plt.close(fig)
    # Deterministic examples: first initially correct sample in four named classes,
    # selected without conditioning on whether an attack succeeds.
    show_classes = ['2S1', 'BRDM2', 'D7', 'T62']
    selected = []
    for name in show_classes:
        label = binding['classes'].index(name)
        pool = [i for i, y in enumerate(clean['labels']) if int(y)==label and int(clean['logits'][i].argmax())==label]
        if pool: selected.append(pool[0])
    columns = ['clean', 'PGD8', 'SRAW0', 'SRAW10', 'SRAW400', 'SMGAA1', 'SMGAA3']
    fig, axes = plt.subplots(len(selected), len(columns), figsize=(15, 2.2*len(selected)), squeeze=False)
    for row, k in enumerate(selected):
        label = binding['classes'][int(clean['labels'][k])]
        for col, name in enumerate(columns):
            image = clean['images'][k] if name == 'clean' else loaded[name]['images'][k]
            prediction = int(clean['logits'][k].argmax()) if name == 'clean' else loaded[name]['per_sample'][k]['adversarial_prediction']
            axes[row, col].imshow(image.squeeze(), cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_title(f'{name}\n{label} → {binding["classes"][prediction]}', fontsize=8)
            axes[row, col].axis('off')
    fig.tight_layout(); fig.savefig(run/'attack_examples.png', dpi=180, facecolor='white'); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    k = selected[0]
    axes[0].imshow(clean['images'][k].squeeze(), cmap='gray', vmin=0, vmax=1); axes[0].set_title('原图')
    axes[1].imshow(loaded['SRAW0']['images'][k].squeeze(), cmap='gray', vmin=0, vmax=1); axes[1].set_title('作者网格零位移重采样')
    error = (loaded['SRAW0']['images'][k]-clean['images'][k]).abs().squeeze()
    h=axes[2].imshow(error, cmap='magma', vmin=0, vmax=.3); axes[2].set_title('绝对差异（色标0～0.3）')
    for ax in axes: ax.axis('off')
    fig.colorbar(h, ax=axes[2], fraction=.046); fig.tight_layout()
    fig.savefig(run/'resampling_control.png', dpi=180, facecolor='white'); plt.close(fig)
    n = summary['PGD8']['samples']; correct = summary['PGD8']['clean_correct']
    text = ['# SAR攻击实现与论文结果对照', '', '日期：2026-11-16。', '',
            '**结论：SRAW与SMGAA已完成作者代码数值核查及当前MSTAR上的实际运行，能够生成后续防御评价使用的攻击缓存；尚未复现原论文数字表。**', '',
            '## 本轮数据、模型与评价范围', '',
            f'- 当前平方根幅度MSTAR v3、单通道128×128 ResNet18；权重SHA256：`{binding["model_sha256"]}`。原完整测试准确率为88.74%，本次另取固定分层子集。',
            f'- 测试图{n}张，各类均衡、在预测之前按种子20261116选定；其中正常分类正确{correct}张。与既有486张正常校准图无交集。',
            '- ASR只以正常分类正确图为分母；PSNR/SSIM统计全部生成输出。当前是单次统一探索性评价，既有源数据曾被用于研究，不是新盲测。',
            '- 先前10张17°验证图仅用于流程检查，独立保存，不与本表15°测试结果合并。',
            '- SRAW是空间位移约束，SMGAA是散射体参数约束，均不是Linf8/255；PGD8才采用像素Linf8/255。不能把不同威胁约束的ASR直接排名为同预算攻击强弱。', '',
            '## 实际结果', '', '| 方法／对照 | 成功误分类/正常正确图 | ASR或对照误分类率 | 处理后总体准确率 | PSNR(dB) | SSIM |', '|---|---:|---:|---:|---:|---:|']
    for name in methods:
        r=summary[name]
        text.append(f'| {name} | {r["successful_attacks"]}/{r["clean_correct"]} | {r["asr_clean_correct"]:.2%} | {r["adversarial_accuracy_all"]:.2%} | {r["psnr_mean_finite_db"]:.2f} | {r["ssim_mean"]:.4f} |')
    text += ['', '**SRAW0是正常重采样对照，不是攻击。**作者在align_corners=False时使用端点[-1,1]输出网格，零控制点位移也不等于恒等采样。其误分类不能全归因于对抗控制点优化。', '',
             '- SRAW10：作者类默认10步、中心控制点上限0.3、其余0.05。',
             '- SRAW400：作者示例脚本400步、中心控制点上限0.15、其余0.003。两者同时改变迭代数和位移界，不是单因素步数消融。',
             '- SMGAA1/3：1或3个散射体，种群100，最多90轮，遵循作者终止条件和末轮候选选择；100候选同批计算。初始化使用均匀88×88坐标池，而非论文SARBake。渲染128×128响应直接与当前128×128输入叠加，不使用论文88×88中心裁切。', '',
             '| SRAW配置 | 正常且零位移仍正确的图 | 在该子集新增错误 | 与零位移共享错误 | 从零位移错误恢复 |', '|---|---:|---:|---:|---:|']
    for name, r in control_analysis.items():
        text.append(f'| {name} | {r["clean_correct_and_zero_resampling_correct"]} | {r["new_errors_beyond_zero_resampling"]} | {r["errors_shared_with_zero_resampling"]} | {r["recovered_from_zero_resampling_errors"]} |')
    text += ['', '这是一项诊断对照，不通过直接相减ASR来断言因果贡献。', '',
             '| SMGAA | 初始种群即误分类比例 | 优化后ASR | 平均轮数 |', '|---|---:|---:|---:|']
    for name in ['SMGAA1','SMGAA3']:
        r=summary[name]
        text.append(f'| {name} | {r["initial_population_asr_clean_correct"]:.2%} | {r["asr_clean_correct"]:.2%} | {r["mean_iterations"]:.1f} |')
    text += ['', '初始种群对照已利用分类器从100个候选中选择，并非不查询模型的随机单散射体基线。', '',
             '### 对后续防御测试的意义', '',
             '- SMGAA提供稀疏散射响应扰动，与PGD像素扰动、SRAW空间形变互补。高平均SSIM不代表局部峰值很小，也不证明物理可实施性。',
             '- SRAW需同时报告正常重采样误报和图像失真，避免将插值敏感性当作检测恶意意图的证据。',
             '- 类别差异明显：本轮SMGAA-3在BTR60上为4/10，在ZSU234上为0/10；逐类图保留成功数及分母，不能以整体ASR替代类别分析。样本较少，仍需扩大样本并重复。', '',
             '## 与论文数字比较', '', '| 方法 | 原论文参考结果 | 本轮对应结果 | 是否相同实验设置 |', '|---|---|---|---|',
             f'| SMGAA-1 | ResNet50 50.2%；八模型均值53.7% | 当前ResNet18 {summary["SMGAA1"]["asr_clean_correct"]:.2%} | 否 |',
             f'| SMGAA-3 | ResNet50 85.3%；八模型均值87.2% | 当前ResNet18 {summary["SMGAA3"]["asr_clean_correct"]:.2%} | 否 |',
             f'| SRAW | 论文ResNet列81.73%；八模型均值78.62% | 类默认10步 {summary["SRAW10"]["asr_clean_correct"]:.2%}；示例400步 {summary["SRAW400"]["asr_clean_correct"]:.2%} | 否 |', '',
             '参考来源：[SMGAA表V](https://arxiv.org/html/2209.04779v1)、[SRAW表II/IV](https://arxiv.org/pdf/2601.10324)。原论文数字仅作为文献参考，不据此计算方法提升或宣称复现通过。', '',
             '### 差异为何不能忽略', '',
             '1. 分类器不同：SMGAA论文为ResNet50等八模型；SRAW仓库的resnet.yaml为三通道depth110。本轮是固定的单通道ResNet18。原论文对应权重未取得，不能将当前更低的正常识别率当作同一被攻击模型。',
             '2. 数据划分不同：SMGAA使用1000张、每类100张且八个模型都正确的测试子集；本轮没有按多个模型联合筛选。SRAW论文随机按3∶1划分，当前沿用17°训练/15°测试，不能为了接近论文数值换成随机混合划分。',
             '3. 预处理与初始化不同：SMGAA原始中心88×88、SARBake初始化；本轮完整切片缩放128×128、冻结全训练集平方根映射与均匀初始化。官方88×88图像及标注已下载，但没有未经验证地搬到当前图像坐标。',
             '4. SRAW参数可复现性有限：论文说前景预算较小、背景较大，作者代码却将边缘参数除以10，且类默认值与示例脚本不同；论文表格没有提供足够信息来唯一确认对应配置。因此分别报告两种作者配置。',
             f'5. 感知质量没有复现：SRAW论文表IV给出PSNR30.09、SSIM0.5724；本轮SRAW10为{summary["SRAW10"]["psnr_mean_finite_db"]:.2f}/{summary["SRAW10"]["ssim_mean"]:.4f}，SRAW400为{summary["SRAW400"]["psnr_mean_finite_db"]:.2f}/{summary["SRAW400"]["ssim_mean"]:.4f}。不能用攻击有效推导“同样隐蔽”。', '',
             '## 实现核验与复用', '',
             f'- 作者官方图像+标注fixture：SMGAA初始化逐值相等；ASCM前向最大误差{author["renderer_max_abs_error"]:.3g}，参数梯度最大误差{author["renderer_gradient_max_abs_error"]:.3g}；两组短程完整优化循环图像最大误差均小于1e-6。',
             f'- SRAW确定性CPU完整循环最大误差{author["sraw_author_CPU_full_loop_max_abs_error"]:.3g}；GPU对照误差{author["sraw_author_GPU_full_loop_max_abs_error"]:.3g}，作者自身相同种子重复误差{author["sraw_author_GPU_self_repeat_max_abs_error"]:.3g}。CUDA反向非确定性单独说明。',
             f'- 当前运行共{validation["attack_outputs_checked"]}份输出已逐图独立重读，使用作者原始成像/TPS函数从保存参数重建，分类结果、ASR、PSNR和SSIM全部核对。参数边界、PGD预算、图像身份和源码绑定通过。',
             '- 18项核心检查、4项SMGAA针对性检查和既有SRAW对照检查通过。',
             f'- 实际运行与缓存：[{run.name}]({run_link}/)；逐图CSV、config.yaml、binding.json、source_snapshot、independent_verification.json均位于此目录。',
             '- 论文、代码来源、运行入口、后续防御测试的缓存读取约定见[说明](README.md)。当前所有恶意攻击只针对分类器，不是检测器自适应攻击。',
             '- 共享GPU时测得的生成耗时仅写入机器日志，不当作隔离硬件推理成本或原论文速度复现。', '',
             f'![攻击与对照结果]({run_link}/attack_summary.png)', '',
             f'![逐类结果及分母]({run_link}/per_class.png)', '',
             f'![固定规则选取的样例]({run_link}/attack_examples.png)', '',
             f'![零位移重采样对照]({run_link}/resampling_control.png)', '']
    report.write_text('\n'.join(text), encoding='utf-8')
    local_links = [target for target in re.findall(r'\]\(([^)]+)\)', '\n'.join(text))
                   if not target.startswith(('https://', 'http://'))]
    for target in local_links:
        if not (report.parent/target).exists():
            raise FileNotFoundError('Broken report link: '+target)
    save_json(run/'final_validation.json', {
        'status': 'passed', 'scope': config['config']['scope'] if 'config' in config else binding['scope'],
        'author_code_verification_status': author['status'],
        'independent_verification_status': validation['status'],
        'outputs_checked': validation['attack_outputs_checked'],
        'local_report_links_checked': len(local_links),
        'report_path': report.relative_to(ROOT).as_posix(),
        'report_sha256': sha256_file(report),
        'summary_sha256': sha256_file(run/'summary.json'),
        'independent_verification_sha256': sha256_file(run/'independent_verification.json'),
        'author_verification_sha256': sha256_file(ROOT/'outputs/sar_attack_reproduction/author_code_verification_20261116/verification.json'),
        'software_versions_sha256': sha256_file(run/'software_versions.json'),
        'report_builder_sha256': sha256_file(Path(__file__)),
        'figures_sha256': {p: sha256_file(run/p) for p in
                          ['attack_summary.png', 'per_class.png', 'attack_examples.png', 'resampling_control.png']}})
    print('REPORT='+str(report))


if __name__ == '__main__': main()
