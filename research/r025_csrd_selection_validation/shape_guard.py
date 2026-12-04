"""Diagnose and guard against feature choices at just one spatial scale."""
from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np
import torch
from torchvision.models.swin_transformer import SwinTransformer
import yaml

from confirm_cifar100 import DEFAULT
from diagnose import ROOT, empirical_rate, read_json, write_csv
from equal_budget import prior_run


@torch.inference_mode()
def feature_grids(model, names, images):
    values, handles = {}, []
    body = getattr(model, 'backbone', model)
    spatial = slice(1, 3) if isinstance(body, SwinTransformer) else slice(-2, None)
    modules = dict(body.named_modules())
    for name in names:
        def save_grid(_, __, output, key=name):
            values[key] = tuple(output.shape[spatial]) if torch.is_tensor(output) and output.ndim == 4 else None
        handles.append(modules[name].register_forward_hook(save_grid))
    try:
        model(images)
    finally:
        for hook in handles:
            hook.remove()
    missing = set(names) - values.keys()
    if missing:
        raise ValueError(f'Cannot recover runtime grids for {sorted(missing)}')
    return [values[name] for name in names]


def guarded_blocks(grids, choices, depth=3):
    """Abstain when no monotone spatial stages exist or coverage is already multi-scale."""
    stages = [(grid, list(items)[-1][0]) for grid, items in itertools.groupby(enumerate(grids), key=lambda x: x[1])
              if grid is not None]
    chosen_grids = {grids[index] for blocks, _ in choices for index in blocks}
    if len(stages) < depth or None in chosen_grids or len(chosen_grids) != 1:
        return None
    for ((h, w), _), ((hh, ww), _) in itertools.pairwise(stages):
        if not (hh <= h and ww <= w and (hh < h or ww < w)):
            return None
    return [i for _, i in stages[-depth:]]


def co_misses(path, fpr):
    with np.load(path, allow_pickle=False) as data:
        y, prediction = data['labels'], data['predictions']
        eligible = (prediction[0] == y) & (prediction[1:] != y)
        verdicts = []
        for key in ('global_balanced', 'uniform_anchor', 'baseline_fixed', 'fixed_two_branch_max'):
            score = data[key][:, -len(y):]
            cut = empirical_rate(score[0], fpr)
            verdicts.append(score[1:] > cut)
        a, b, base, ensemble = verdicts
    cases = ('pgd', 'autoattack')
    rows = []
    for index, case in enumerate(cases):
        good = eligible[index]
        missed = ~a[index] & ~b[index] & good
        rows.append(dict(condition=case, successful=int(good.sum()), both_miss=int(missed.sum()),
                         old_stages_catch=int((missed & base[index]).sum()),
                         ensemble_miss=int((~ensemble[index] & good).sum()),
                         ensemble_missed_caught_by_old=int((~ensemble[index] & base[index] & good).sum())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_run')
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    experiment = prior_run.config(ROOT / args.config)
    target = ROOT / args.confirmation_run
    source = ROOT / experiment['discovery_run']
    mstar = ROOT / experiment['mstar_geometry_run']
    c10 = ROOT / experiment['cifar_geometry_run']
    base_cfg = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf-8'))
    snapshot = ROOT / base_cfg['source_snapshot']
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from torchvision.datasets import CIFAR10, CIFAR100
    from torchvision.transforms import Compose, Resize, ToTensor
    from advdetect.datasets.mstar import MstarImages
    from advdetect.models.mstar import MstarClassifier
    from advdetect.models.classifier import load_classifier
    from advdetect.utils.artifacts import sha256_file

    info = read_json(source / 'discovered.json')
    locks = {**read_json(mstar / 'locked_before_cache.json')['models'],
             'cifar10_resnet18': read_json(c10 / 'locked_before_cache.json'),
             'cifar100_resnet50': read_json(target / 'locked_before_cache.json')}
    if sha256_file(target / 'locked_before_cache.json') != read_json(target / 'audit.json')['lock_sha256']:
        raise ValueError('The confirmation lock does not match its audit')
    device = torch.device(base_cfg['device'])
    data = MstarImages(ROOT / base_cfg['dataset'] / 'train')
    examples = torch.stack([data[i][0] for i in (0, 1)]).to(device)
    torch.set_num_threads(2)
    output = []
    for model_id, lock in locks.items():
        if model_id in prior_run.MODELS:
            path = ROOT / base_cfg['weights'] / base_cfg['checkpoints'][model_id]
            if sha256_file(path) != info[model_id]['checkpoint_sha256']:
                raise ValueError(f'Classifier identity differs for {model_id}')
            model = MstarClassifier(torch.load(path, map_location='cpu', weights_only=True)).to(device).eval()
            names = [row['path'] for row in info[model_id]['retained']]
            grid = feature_grids(model, names, examples)
            rules = lock['rules']
        else:
            is_c100 = model_id == 'cifar100_resnet50'
            original = (ROOT / experiment['confirmation']['autoattack_run'] if is_c100 else
                        ROOT / 'outputs/layer_contribution_full_eval/20261104_001919_layer-contribution-full-test_b87f3b')
            cfg = yaml.safe_load((original / 'config.yaml').read_text(encoding='utf-8'))
            cfg['model']['checkpoint'] = str(ROOT / cfg['model']['checkpoint'])
            expected = (read_json(target / 'audit.json')['checkpoint_sha256'] if is_c100 else
                        read_json(c10 / 'audit.json')['checkpoint_sha256'])
            if sha256_file(ROOT / cfg['model']['checkpoint']) != expected:
                raise ValueError(f'Classifier identity differs for {model_id}')
            model, _ = load_classifier(cfg, device)
            clip = Compose([Resize((224, 224)), ToTensor()]) if is_c100 else ToTensor()
            train_type = CIFAR100 if is_c100 else CIFAR10
            source_data = train_type(str(ROOT / cfg['dataset']['root']), train=True, download=False, transform=clip)
            images = torch.stack([source_data[i][0] for i in (0, 1)]).to(device)
            names = lock['hooked_paths'] if is_c100 else lock['candidate_paths']
            grid = feature_grids(model, names, images)
            rules = lock['choices'] if is_c100 else lock['rules']
        proposed = guarded_blocks(grid, [rules[x] for x in ('global_balanced', 'uniform_anchor')])
        if proposed is not None and model_id == 'cifar100_resnet50' and proposed != rules['baseline_fixed'][0]:
            raise ValueError('The guarded configuration requires fresh evaluation')
        output.append(dict(model=model_id, selected_first=[names[i] for i in rules['global_balanced'][0]],
                           selected_second=[names[i] for i in rules['uniform_anchor'][0]],
                           grids_first=[grid[i] for i in rules['global_balanced'][0]],
                           grids_second=[grid[i] for i in rules['uniform_anchor'][0]],
                           all_grids=[str(x) for x in dict.fromkeys(grid) if x is not None],
                           fallback=[names[i] for i in proposed] if proposed is not None else []))
        del model
    paired = co_misses(target / 'scores.npz', base_cfg['target_fpr'])
    write_csv(target / 'shape_and_shared_misses.csv', paired)
    write_csv(target / 'shape_guard.csv', output)
    path = target / 'shape_guard.md'
    lines = ['# 双分支集中在单一尺度的事后诊断', '',
             '实际运行正常图读取各计算块输出的空间尺寸，按相邻的严格降采样划阶段。'
             '两个分支合计只有一个空间尺度、而主干存在至少三个时，尝试从最深三个阶段各取末块。规则在看到复验结果后拟定。', '',
             '| 模型 | 分支 1 网格 | 分支 2 网格 | 自动回退层 |', '|---|---|---|---|']
    for row in output:
        lines.append(f"| {row['model']} | {row['grids_first']} | {row['grids_second']} | {row['fallback'] or '未触发'} |")
    lines.extend(['', '## CIFAR-100 两个分支同时漏掉了多少图', '',
                  '每个分支单独在 5% 正常误报点比较。下表只统计原图判对、缓存图判错的样本。', '',
                  '| 条件 | 样本数 | 双分支同时漏报 | 其中旧三阶段检出 | 归一化融合漏报 | 其中旧三阶段检出 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for row in paired:
        lines.append('| ' + ' | '.join(map(str, row.values())) + ' |')
    path.write_text('\n'.join(lines + ['']), encoding='utf-8')
    print(path, flush=True)


if __name__ == '__main__':
    main()
