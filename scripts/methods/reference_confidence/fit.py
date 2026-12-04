"""只依赖原始CIFAR和两份模型资产，正常拟合与校准工程组合。"""
from pathlib import Path
import argparse
import inspect
import os
import sys
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.datasets.cifar import build_data, make_loader, IndexedSubset, stratified_partition
from advdetect.detectors.proposed.reference_confidence import ReferenceConfidenceDetector
from advdetect.models import load_classifier
from advdetect.evaluation.metrics import calibrate_threshold
from advdetect.utils.config import load_config, resolve_path
from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file, stable_hash, choose_device, seed_everything
from advdetect.models.robust_reference import load_reference as load_anchor
from scripts.methods.reference_confidence.export import IMPLEMENTATION, load_export


def run(config, directory):
    cfg = config['reference_confidence_fit']; seed_everything(config['seed'])
    torch.set_num_threads(config['cpu_threads']); device = choose_device(config['device'])
    output = resolve_path(cfg['checkpoint']); temporary = output.with_suffix('.pending.pt')
    if output.exists() or temporary.exists():
        raise FileExistsError('Choose a new immutable fit checkpoint: ' + str(output))
    for path, expected in [(resolve_path(config['model']['checkpoint']), cfg['expected_classifier_sha256']),
                           (resolve_path(config['anchor']['checkpoint']), cfg['expected_anchor_sha256'])]:
        if sha256_file(path) != expected:
            raise ValueError('Unexpected model weight: ' + str(path))
    data, manifest = build_data(config)
    if manifest['data_sha256'] != cfg['expected_data_sha256']:
        raise ValueError('CIFAR identity differs from the configured assets')
    fit = data['fit']
    local, _ = stratified_partition([fit.source.targets[i] for i in fit.indices], cfg['normal_fit_size'], cfg['normal_fit_seed'])
    ids = [fit.indices[i] for i in local]
    if stable_hash(ids) != cfg['expected_fit_ids_sha256']:
        raise ValueError('Normal fit identities differ from the declared recipe')
    calibration_ids = list(range(*cfg['normal_calibration_range']))
    if not calibration_ids or min(calibration_ids) < 0 or max(calibration_ids) >= len(data['test'].source):
        raise ValueError('Invalid normal calibration indices')
    model, _ = load_classifier(config, device); reference = load_anchor(config).to(device)
    architecture_sha = sha256_file(Path(inspect.getsourcefile(type(reference))))
    if architecture_sha != cfg['expected_external_architecture_sha256']:
        raise ValueError('External architecture differs')
    detector = ReferenceConfidenceDetector(model, reference, cfg['dimension'], cfg['classes'], cfg['feature_module']).to(device)
    features = []; logits = []; seen = []
    normal_fit = IndexedSubset(fit.source, ids, 'reference_confidence_normal_fit')
    with torch.no_grad():
        for batch, (images, _, indices) in enumerate(make_loader(normal_fit, config)):
            captured = []
            handle = reference.get_submodule(cfg['feature_module']).register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
            try:
                reference(images.to(device))
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError('Expected exactly one reference feature')
            features.append(captured[0].cpu()); logits.append(model(images.to(device)).cpu()); seen.extend(indices.tolist())
            if batch % 100 == 0:
                print(f'Normal fit features {len(seen)}/{len(ids)}', flush=True)
        if seen != ids:
            raise ValueError('Normal fit order changed')
        features = torch.cat(features); logits = torch.cat(logits)
        detector.fit_cached(features, logits, cfg['ridge'])
        calibration = IndexedSubset(data['test'].source, calibration_ids, 'reference_confidence_normal_calibration')
        scores = []
        for images, _, _ in make_loader(calibration, config):
            scores.append(detector.score(images.to(device)).cpu())
        scores = torch.cat(scores)
    threshold = calibrate_threshold(scores.numpy(), cfg['target_fpr'])
    identity = {'classifier_sha256': cfg['expected_classifier_sha256'], 'anchor_sha256': cfg['expected_anchor_sha256'],
        'classifier_code_sha256': sha256_file(ROOT / 'src/advdetect/models/backbones.py'),
        'detector_code_sha256': sha256_file(IMPLEMENTATION), 'external_architecture_sha256': architecture_sha}
    payload = {'format': 'advdetect_reference_confidence_v1', 'state': detector.state(), 'threshold': threshold['threshold'],
        'config': {'model': config['model'], 'anchor': config['anchor']}, 'identity': identity, 'source': str(directory),
        'resource_note': 'Public adversarially trained Sehwag2021Proxy_R18 used 10M synthetic images.',
        'evaluation_status': 'Normal-only fitted and calibrated asset; adaptive performance must be separately evaluated.'}
    output.parent.mkdir(parents=True, exist_ok=True); torch.save(payload, temporary)
    loaded, _, _ = load_export(temporary, device)
    with torch.no_grad():
        sample = torch.stack([data['test'].source[i][0] for i in calibration_ids[:config['batch_size']]]).to(device)
        torch.testing.assert_close(loaded.score(sample), detector.score(sample), rtol=0, atol=0)
    if output.exists():
        raise FileExistsError(output)
    temporary.rename(output)
    torch.save({'features': features, 'logits': logits, 'ids': torch.tensor(ids)}, directory / 'normal_fit_cache.pt')
    torch.save({'ids': torch.tensor(calibration_ids), 'scores': scores}, directory / 'normal_calibration.pt')
    save_json(directory / 'calibration.json', threshold)
    save_json(directory / 'identity.json', {'model': identity, 'data_sha256': manifest['data_sha256'],
        'normal_fit_ids': ids, 'normal_fit_ids_sha256': stable_hash(ids), 'normal_calibration_source': 'official_test',
        'normal_calibration_ids': calibration_ids, 'fit_and_calibration_are_separate_sources': True,
        'checkpoint': str(output), 'checkpoint_sha256': sha256_file(output),
        'fit_script_sha256': sha256_file(Path(__file__)), 'scope': cfg['scope'],
        'evaluation_samples_scored': False, 'adaptive_validation_complete': False})
    print('FITTED_CHECKPOINT=' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/methods/reference_confidence/cifar10_fit.yaml')
    parser.add_argument('--device')
    args = parser.parse_args(); config = load_config(args.config)
    if args.device:
        config['device'] = args.device
    directory = create_run(config, 'reference-confidence-fit')
    (directory/'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    save_json(directory / 'worker.json', {'pid': os.getpid()}); print('RUN_DIRECTORY=' + str(directory), flush=True)
    try:
        run(config, directory); finish_run(directory, 'complete')
    except BaseException as exc:
        finish_run(directory, 'failed', error=str(exc)); raise


if __name__ == '__main__':
    main()
