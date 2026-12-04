"""Exercise the optional selector with only a classifier and normal images."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Subset
import yaml

from confirm_cifar100 import DEFAULT
from deploy import fit_guarded
from diagnose import ROOT, read_json
from equal_budget import prior_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--config', default=DEFAULT)
    args = p.parse_args()
    cfg = prior_run.config(ROOT / args.config)
    prior = ROOT / cfg['discovery_run']
    runtime = yaml.safe_load((prior / 'config.yaml').read_text(encoding='utf-8'))
    snapshot = ROOT / runtime['source_snapshot']
    sys.path[:0] = [str(snapshot), str(snapshot / 'src')]
    from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import save_json, sha256_file

    train_root = ROOT / runtime['dataset']
    dataset = {name: MstarImages(train_root / name) for name in ('train', 'test')}
    data = read_json(train_root / 'conversion_manifest.json')
    records = {row['output']: row['parent_scene'] for row in data['records']}
    test_groups = np.asarray([records[Path(path).relative_to(train_root).as_posix()]
                              for path, _ in dataset['test'].dataset.samples])
    split = read_json(prior / 'split.json')
    dev, cal, ev = (np.asarray(split[key]) for key in ('development', 'calibration', 'evaluation'))
    names = [set(test_groups[x]) for x in (dev, cal, ev)]
    if len(set.union(*names)) != sum(map(len, names)):
        raise ValueError('Normal probe scenes overlap')

    def batches(ids):
        return prior_run.clean_batches(Subset(dataset['test'], ids.tolist()), runtime['batch_size'])

    confirmation = cfg['confirmation']
    setup = dict(detector=runtime, geometry=confirmation['geometry'], study=confirmation,
                 calibration_seed=cfg['ensemble']['seed'])
    checkpoints = read_json(prior / 'discovered.json')
    weights = ROOT / runtime['weights']
    out = {}
    torch.set_num_threads(4)
    for model, path in [('resnet18', runtime['checkpoints']['resnet18']),
                        ('aconvnet_structure_only', runtime['architecture_probe_checkpoint'])]:
        if sha256_file(weights / path) != checkpoints[model]['checkpoint_sha256']:
            raise ValueError('Probe checkpoint binding changed')
        state = torch.load(weights / path, map_location='cpu', weights_only=True)
        validate_classifier_dataset(state, train_root)
        detector, selection = fit_guarded(MstarClassifier(state), torch.stack([dataset['train'][i][0] for i in (0, 1)]),
            len(dataset['train'].classes), prior_run.clean_batches(dataset['train'], runtime['batch_size']), dataset['train'].targets,
            batches(dev), np.asarray(dataset['test'].targets)[dev], test_groups[dev], batches(cal), test_groups[cal],
            setup, torch.device(runtime['device']))
        predicted, value = detector.score(batches(ev))
        screened, alarms = detector.predict(batches(ev))
        np.testing.assert_array_equal(screened, predicted)
        np.testing.assert_array_equal(alarms, value > detector.threshold)
        out[model] = dict(selection, threshold=detector.threshold, normal_examples=len(alarms),
                          normal_alarms=int(alarms.sum()), matching_decisions=True)
        print(f'{model}: {len(alarms)} matching decisions without manually selected paths.', flush=True)
    save_json(args.output, out)


if __name__ == '__main__':
    main()
