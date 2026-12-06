"""Context-only and center-only pixel probes under matched readout capacity."""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

from extract import load_config, read_data, read_json, resolve_path
from compare import write_csv
from probe import angle_error, fit_targets, representations


def pixels(images, region, halfwidth, grid):
    if region == 'full':
        view = images
    else:
        mask = torch.zeros_like(images[:1])
        center = images.shape[-1] // 2
        mask[:, :, center - halfwidth:center + halfwidth, center - halfwidth:center + halfwidth] = 1
        view = images * (mask if region == 'center' else 1 - mask)
    return F.adaptive_avg_pool2d(view, (grid, grid)).flatten(1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    run = resolve_path(args.run)
    config = load_config(run / 'config.yaml')
    options = config['information']
    headers = read_json(run / 'identities.json')
    _, _, train, train_labels, train_rows = read_data({**config, 'split': 'train'})
    _, _, test, test_labels, test_rows = read_data({**config, 'split': 'test'})
    for records, role in ((train_rows, 'train'), (test_rows, 'test')):
        if [r['path'] for r in records] != [r['path'] for r in headers[role]]:
            raise ValueError('Pixel probe split differs from the feature probe split')
    train_angle = np.array([r['angle'] for r in headers['train']])
    test_angle = np.array([r['angle'] for r in headers['test']])
    rows = []
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for region in ('full', 'center', 'periphery'):
            sizes = (options.get('pixel_center_halfwidth', 48), options.get('pixel_grid', 16))
            fit, held = representations(pixels(train, region, *sizes), pixels(test, region, *sizes),
                                        options['probe_width'])
            classification, angle, _, _ = fit_targets(
                fit, held, train_labels.numpy(), test_labels.numpy(), train_angle,
                np.zeros((len(train), 2)), options['ridge_alpha'], options['seed'],
            )
            error = angle_error(angle[:, :2], test_angle)
            rows.append(dict(region=region, center_halfwidth=sizes[0], grid=sizes[1],
                             class_balanced=balanced_accuracy_score(test_labels.numpy(), classification),
                             angle_mae=error.mean(), angle_within_30=(error <= 30).mean()))
    write_csv(run / 'context_metrics.csv', rows)
    for row in rows:
        print(f'{row["region"]}: balanced class={row["class_balanced"]:.3f}, angle MAE={row["angle_mae"]:.2f}',
              flush=True)


if __name__ == '__main__':
    main()
