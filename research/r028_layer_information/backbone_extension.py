"""Run direct six-attack comparisons after the registered MobileNetV3 training finishes."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import torch
import yaml

from evaluate_six_attacks import create_run, finish_run, load_config, read_json, resolve_path, save_json, sha256_file
from scripts.studies.sar_benchmark.generate_standard_attacks import attack_variants, run as generate


DEFAULT = 'configs/experiments/studies/sar_benchmark/mstar_backbone_extension.yaml'


def reuse_attacks(settings, config, output, name):
    if not settings.get('existing_attacks'):
        return
    source = resolve_path(settings['existing_attacks'])
    checkpoint = resolve_path(settings['checkpoint'])
    for condition, _, attack in attack_variants(config, 10):
        old = source / name / condition
        if not (old / 'manifest.json').is_file():
            continue
        manifest = read_json(old / 'manifest.json')
        if manifest['checkpoint_sha256'] != sha256_file(checkpoint) or manifest['attack'] != attack:
            continue
        folder = output / name / condition
        folder.mkdir(parents=True)
        for filename, key in [('adv_images.npy', 'adv_sha256'), ('scores.npz', 'scores_sha256')]:
            if sha256_file(old / filename) != manifest[key]:
                raise ValueError('Existing attack cache changed')
            os.link(old / filename, folder / filename)
        manifest.update(directory=str(folder), checkpoint=str(checkpoint))
        save_json(folder / 'manifest.json', manifest)
        print(f'{name}: reused verified {condition}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    args = parser.parse_args()
    settings = load_config(args.config)
    output = create_run(settings, 'mstar-backbone-extension')
    print(f'SUITE_DIR={output}', flush=True)
    training = resolve_path(settings['training_result'])
    while not training.is_file():
        print('Waiting for registered MobileNetV3 training completion', flush=True)
        sleep(30)
    completed = {}
    try:
        for name, model in settings['models'].items():
            model = dict(model)
            if model['checkpoint'] is None:
                model['checkpoint'] = read_json(training)['checkpoint']
            attack = load_config(settings['attack_template'])
            attack['checkpoints'] = {name: model['checkpoint']}
            attack['batch_size'] = model['batch_size']
            attack['output_root'] = str(output / 'attacks')
            for variant in attack['attacks']:
                if variant['name'] == 'autoattack':
                    variant['seed'] = 42
            attack_output = create_run(attack, f'{name}-direct-attacks')
            reuse_attacks(model, attack, attack_output, name)
            print(f'{name}: generating direct attacks at {attack_output}', flush=True)
            generate(attack, attack_output)
            finish_run(attack_output, 'complete')
            gc.collect()
            torch.cuda.empty_cache()
            config = load_config(settings['detector_template'])
            config['checkpoints'] = {name: model['checkpoint']}
            config['expected_architecture'] = model['architecture']
            config['evaluation_cache'] = str(attack_output)
            config['batch_size'] = model['batch_size']
            config['features'] = {name: dict(stages=model['stages'], lr_layers=model['lr_layers'], head=model['head'])}
            config['aconvnet_replay'].update(backbone_blocks=model['blocks'], widths=model['widths'],
                                           batch_size=model['batch_size'])
            config.pop('fitted_state', None)
            config.pop('fitted_state_sha256', None)
            if model.get('fitted_state'):
                config['fitted_state'] = model['fitted_state']
                config['fitted_state_sha256'] = sha256_file(resolve_path(model['fitted_state']))
            config['output_root'] = str(output / 'detectors' / name)
            cfg_path = output / f'{name}_detectors.yaml'
            cfg_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
            script = Path(__file__).with_name('evaluate_aconvnet_direct.py')
            subprocess.run([sys.executable, '-u', '-X', 'utf8', str(script), '--config', str(cfg_path)], check=True)
            found = list(resolve_path(config['output_root']).glob('*/metadata.json'))
            if len(found) != 1 or read_json(found[0])['status'] != 'evaluation_complete':
                raise ValueError('Detector evaluation did not complete')
            completed[name] = dict(attacks=str(attack_output), detectors=str(found[0].parent))
            save_json(output / 'completed.json', completed)
    except BaseException as error:
        finish_run(output, 'failed', error=str(error))
        raise
    finish_run(output, 'complete', completed=completed)


if __name__ == '__main__':
    main()
