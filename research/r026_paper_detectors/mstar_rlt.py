"""Run the author's RLT module with a frozen grayscale MSTAR ResNet18."""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys

import numpy as np
from scipy.special import ndtri
import torch
from torch import nn
from torch.utils.data import DataLoader

from mstar_paper_detectors import (
    calibrate_threshold, choose_device, create_run, finish_run, load_benchmark, load_config,
    read_data, read_json, resolve_path, save_json, sha256_file, summarize, write_csv,
)
from advdetect.utils.artifacts import seed_everything


def load_upstream(config):
    root = resolve_path(config['upstream_root'])
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    changed = subprocess.check_output(
        ['git', '-C', str(root), 'status', '--porcelain', '--', 'src/model.py', 'src/config.py'], text=True,
    ).strip()
    if head != config['upstream_commit'] or changed:
        raise ValueError('RLT source differs from the pinned upstream snapshot')
    original_config = sys.modules.get('config')
    try:
        for name in ('config', 'model'):
            path = root / 'src' / f'{name}.py'
            spec = importlib.util.spec_from_file_location(name if name == 'config' else 'afls_upstream', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if name == 'config':
                sys.modules['config'] = module
    finally:
        if original_config is None:
            sys.modules.pop('config', None)
        else:
            sys.modules['config'] = original_config
    return module.ModelWrapper


def build_wrapper(config, classifier, image_size, device):
    wrapper_class = load_upstream(config)
    wrapper = wrapper_class(classifier.backbone, config['hooks'], config['dimensions'],
                            len(classifier.classes), image_size).to(device)
    tester = wrapper.tester_model
    # The upstream mask is RGB. Each SAR pixel instead has one multiplicative coefficient.
    tester.aug_masks = nn.Parameter(torch.ones_like(tester.aug_masks[:, :1]))
    return wrapper


def forward(wrapper, classifier, batch, device, train=False):
    batch = batch.to(device, memory_format=torch.channels_last)
    return wrapper(classifier.normalize(batch), unnorm=batch, transform_norm=classifier.normalize,
                   during_train=train)


def share_identical_masks(wrapper, classifier, sample, device, output):
    wrapper.eval()
    tester = wrapper.tester_model
    masks = tester.aug_masks
    count = len(masks)
    pattern = torch.linspace(0.98, 1.02, masks.shape[-1], device=device)
    with torch.no_grad():
        masks.copy_(torch.ones_like(masks) * pattern)
    *_, full_rt, full_lt = forward(wrapper, classifier, sample, device)
    full_gradient, = torch.autograd.grad(full_lt.mean(), masks)
    tester.aug_masks = nn.Parameter(masks[:1].detach().clone())
    *_, tied_rt, tied_lt = forward(wrapper, classifier, sample, device)
    tied_gradient, = torch.autograd.grad(tied_lt.mean(), tester.aug_masks)
    torch.testing.assert_close(full_rt, tied_rt)
    torch.testing.assert_close(full_lt, tied_lt.expand_as(full_lt))
    torch.testing.assert_close(full_gradient, (tied_gradient / count).expand_as(full_gradient),
                               atol=1e-6, rtol=1e-4)
    save_json(output / 'mask_equivalence.json', dict(
        branches=count, rt_max_abs=float((full_rt - tied_rt).detach().abs().max()),
        lt_max_abs=float((full_lt - tied_lt.expand_as(full_lt)).detach().abs().max()),
        gradient_max_abs=float((full_gradient - tied_gradient / count).abs().max()),
    ))
    with torch.no_grad():
        tester.aug_masks.fill_(1)
    return count


def fit(wrapper, classifier, train, config, device, batch_size, output):
    divisor = (share_identical_masks(wrapper, classifier, train[:4], device, output)
               if config['share_identical_masks'] else 1)
    optimizer = torch.optim.AdamW([
        dict(params=wrapper.tester_model.adapters.parameters(), lr=config['learning_rate']),
        dict(params=[wrapper.tester_model.aug_masks], lr=config['mask_learning_rate']),
    ], weight_decay=config['weight_decay'])
    if len(train) % batch_size == 1:
        raise ValueError('An isolated final batch would break upstream BatchNorm')
    loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    wrapper.train()
    classifier.eval()
    history = []
    for epoch in range(1, config['epochs'] + 1):
        totals = torch.zeros(2, device=device)
        for batch in loader:
            _, features, recovered, _, _, lt = forward(wrapper, classifier, batch, device, train=True)
            recovery = torch.stack([(actual - estimate).square().mean()
                                    for actual, estimate in zip(features[:-1], recovered, strict=True)]).sum()
            lt_loss = lt.mean()
            loss = recovery + lt_loss
            if not bool(loss.isfinite()):
                raise FloatingPointError(f'Nonfinite upstream training loss at epoch {epoch}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Identical initialization and no branch randomness give identical masks.
            # Restore the original per-mask gradient scale before AdamW.
            wrapper.tester_model.aug_masks.grad.div_(divisor)
            optimizer.step()
            totals += torch.stack([recovery.detach(), lt_loss.detach()]) * len(batch)
        recovery_mean, lt_mean = (totals / len(train)).tolist()
        history.append(dict(epoch=epoch, recovery_loss=recovery_mean, logit_loss=lt_mean))
        save_json(output / 'fit_history.json', history)
        if epoch == 1 or epoch % 5 == 0 or epoch == config['epochs']:
            print(f'RLT epoch {epoch:02d}: RT loss {recovery_mean:.5f}, LT loss {lt_mean:.5f}', flush=True)
    wrapper.eval()


@torch.inference_mode()
def raw_scores(wrapper, classifier, batches, device):
    scores = []
    for batch in batches:
        *_, rt, lt = forward(wrapper, classifier, batch, device)
        scores.append(torch.stack([rt.sum(-1), lt.mean(dim=(1, 2))], dim=1).cpu().numpy())
    array = np.concatenate(scores).astype(np.float64)
    if not np.isfinite(array).all():
        raise FloatingPointError('Nonfinite upstream RLT scores')
    return array


def normalize_scores(raw, cdf_reference):
    n = len(cdf_reference)
    quantiles = np.stack([
        (np.searchsorted(np.sort(reference), values, side='right') + 0.5) / n
        for reference, values in zip(cdf_reference.T, raw.T, strict=True)
    ], axis=1)
    rt, lt = ndtri(np.clip(quantiles, 0.5 / n, 1 - 0.5 / n)).T ** 2
    return dict(RT=rt, LT=lt, RLT=rt + lt)


def run(config, output):
    seed_everything(config['seed'])
    torch.set_num_threads(config['cpu_threads'])
    device = choose_device(config['device'])
    name = 'resnet18'
    previous, baseline, manifest, checkpoint, classifier, val, test, labels, groups = load_benchmark(
        config, name, device,
    )
    _, _, train, _, train_rows = read_data({**baseline, 'split': 'train'})
    if train_rows != manifest['train']:
        raise ValueError('Training samples differ from the benchmark split')
    cdf_ids = [row['id'] for row in manifest['selection']]
    calibration_ids = [row['id'] for row in manifest['calibration']]
    if set(cdf_ids) & set(calibration_ids):
        raise ValueError('CDF and threshold splits overlap')
    settings = config['rlt']
    batch_size = config['batch_size']
    wrapper = build_wrapper(settings, classifier, train.shape[-1], device)
    fit(wrapper, classifier, train, settings, device, batch_size, output)
    torch.save(wrapper.tester_model.state_dict(), output / 'tester.pt')
    cdf = raw_scores(wrapper, classifier, val[cdf_ids].split(batch_size), device)
    threshold_raw = raw_scores(wrapper, classifier, val[calibration_ids].split(batch_size), device)
    normal_scores = normalize_scores(threshold_raw, cdf)
    calibrations = {method: calibrate_threshold(scores, config['target_fpr'])
                    for method, scores in normal_scores.items()}
    save_json(output / 'locked_configuration.json', dict(
        cdf_ids=cdf_ids, calibration_ids=calibration_ids, calibrations=calibrations, train_size=len(train),
        upstream_commit=settings['upstream_commit'], checkpoint_sha256=sha256_file(checkpoint),
        split_sha256=sha256_file(previous / 'split_manifest.json'), evaluation_cache=baseline['evaluation_cache'],
    ))

    clean = normalize_scores(raw_scores(wrapper, classifier, test.split(batch_size), device), cdf)
    arrays = dict(cdf_raw=cdf, calibration_raw=threshold_raw, labels=labels)
    arrays.update({f'{method}_clean': values for method, values in clean.items()})
    rows = []
    for condition, path, clean_pred, adv_pred in groups:
        print(f'{name}: RLT {condition}', flush=True)
        images = np.load(path, mmap_mode='r', allow_pickle=False)
        batches = (torch.from_numpy(images[start:start + batch_size].copy())
                   for start in range(0, len(images), batch_size))
        raw = raw_scores(wrapper, classifier, batches, device)
        for method, values in normalize_scores(raw, cdf).items():
            arrays[f'{method}_{condition}'] = values
            rows.append(summarize(name, method, condition, clean[method], values, clean_pred,
                                  adv_pred, labels, calibrations[method]))
    np.savez_compressed(output / 'scores.npz', **arrays)
    rows.extend(row for row in read_json(previous / 'metrics.json')
                if row['model'] == name and row['method'] in ('LR', 'CSRD', 'DoFA'))
    save_json(output / 'metrics.json', rows)
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    write_csv(output / 'metrics.csv', [{key: row.get(key) for key in fields} for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/studies/paper_detectors/mstar_rlt.yaml')
    args = parser.parse_args()
    config = load_config(args.config)
    output = create_run(config, 'mstar-rlt')
    print(f'RUN_DIR={output}', flush=True)
    try:
        run(config, output)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete')


if __name__ == '__main__':
    main()
