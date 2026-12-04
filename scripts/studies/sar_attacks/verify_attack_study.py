"""Re-read saved float32 cases, render with author routines, replay predictions."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import argparse
import json
import numpy as np
import torch
from skimage.metrics import structural_similarity
from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r016_sar_attack_reproduction.oracles import smgaa_author, sraw_author


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run-dir', required=True)
    args = parser.parse_args(); run = resolve_path(args.run_dir)
    cfg = load_config(run/'config.yaml')
    binding = json.loads((run/'binding.json').read_text(encoding='utf-8'))
    metadata = json.loads((run/'metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete':
        raise ValueError('Only verify a completed study')
    for path, digest in binding['source_hashes'].items():
        if sha256_file(ROOT/path) != digest or sha256_file(run/'source_snapshot'/path) != digest:
            raise ValueError('Execution source changed: '+path)
    model_path = resolve_path(cfg['model']['checkpoint'])
    root = resolve_path(cfg['dataset']['root'])
    assert sha256_file(model_path) == binding['model_sha256']
    assert sha256_file(root/'conversion_manifest.json') == binding['conversion_manifest_sha256']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device(cfg['device'])
    payload = torch.load(model_path, map_location='cpu', weights_only=False)
    validate_classifier_dataset(payload, root)
    model = MstarResNet18(payload).to(device).eval().requires_grad_(False)
    data = MstarImages(root/cfg['dataset']['split'])
    clean = torch.load(run/'clean.pt', map_location='cpu', weights_only=False)
    assert clean['binding_sha256'] == binding['binding_sha256']
    for k, entry in enumerate(binding['entries']):
        image, label, identity = data[entry['id']]
        assert sha256_file(root/entry['path']) == entry['png_sha256']
        assert label == entry['label'] == int(clean['labels'][k]) and identity == clean['ids'][k]
        torch.testing.assert_close(image, clean['images'][k], atol=0, rtol=0)
    with torch.no_grad():
        clean_logits = torch.cat([model(x[None].to(device)).cpu() for x in clean['images']])
    torch.testing.assert_close(clean_logits.argmax(1), clean['logits'].argmax(1))
    labels = clean['labels']; correct = clean_logits.argmax(1) == labels
    official_asc, official_tps = smgaa_author(), sraw_author()
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    checked = {}
    for method in cfg['methods']:
        name, kind = method['name'], method['kind']
        cached = torch.load(run/f'{name}.pt', map_location='cpu', weights_only=False)
        assert cached['ids'] == clean['ids']
        assert cached['binding_sha256'] == binding['binding_sha256'] and cached['method'] == method
        images = cached['images']
        assert images.dtype == torch.float32 and images.shape == clean['images'].shape
        assert torch.isfinite(images).all() and images.min() >= 0 and images.max() <= 1
        errors, predictions, psnr, ssim = [], [], [], []
        for k, identity in enumerate(clean['ids']):
            case = torch.load(run/'cases'/name/f'{identity:05d}.pt', map_location='cpu', weights_only=False)
            torch.testing.assert_close(images[k:k+1], case['image'], atol=0, rtol=0)
            assert case['binding_sha256'] == binding['binding_sha256'] and case['method'] == method
            image = clean['images'][k:k+1].to(device)
            detail = cached['details'][k]
            with torch.no_grad():
                if kind == 'smgaa':
                    theta = detail['theta'].to(device)
                    assert theta.shape == (1, method['scatterers'], 7) and torch.isfinite(theta).all()
                    assert (theta >= official_asc['EPS_min']).all() and (theta <= official_asc['EPS_max']).all()
                    expected_types = torch.tensor(official_asc['PFset'][detail['scatterer_type_indices'], 3], device=device)
                    torch.testing.assert_close(theta[0, :, 3].double(), expected_types.double(), atol=0, rtol=0)
                    delta = official_asc['ASCimaging'](theta)
                    if method['render_crop_size'] == 88:
                        delta = delta[:, :, 20:108, 20:108]
                    rebuilt = (image+delta).clamp(0, 1)
                elif kind in ('sraw', 'resample_control'):
                    kwargs = dict(device=device)
                    if kind == 'sraw':
                        kwargs.update(center_noise_scale=method['center_noise_scale'], edge_noise_scale=method['edge_noise_scale'])
                    oracle = official_tps['SRAWAttack'](model, **kwargs)
                    displacement = detail['displacement'][0].to(device) if kind == 'sraw' else torch.zeros(3, 3, 2, device=device)
                    if kind == 'sraw':
                        torch.testing.assert_close(oracle.clamp_map(displacement), displacement, atol=1e-7, rtol=0)
                    rebuilt = oracle.vwt(image, displacement).clamp(0, 1)
                else:
                    assert float((images[k:k+1]-clean['images'][k:k+1]).abs().max()) <= method['epsilon']+1e-6
                    rebuilt = images[k:k+1].to(device)
                error = float((rebuilt.cpu()-images[k:k+1]).abs().max()); errors.append(error)
                torch.testing.assert_close(rebuilt.cpu(), images[k:k+1], atol=1e-5, rtol=2e-5)
                out = model(images[k:k+1].to(device)).cpu()[0]
                assert int(out.argmax()) == int(case['logits'].argmax())
                predictions.append(int(out.argmax()))
            mse = float((images[k]-clean['images'][k]).square().mean())
            if mse > 0: psnr.append(float(-10*np.log10(mse)))
            ssim.append(float(structural_similarity(images[k].squeeze().numpy(), clean['images'][k].squeeze().numpy(), data_range=1.)))
        predictions = torch.tensor(predictions)
        successful = int((correct & (predictions != labels)).sum())
        assert successful == summary[name]['successful_attacks'] and int(correct.sum()) == summary[name]['clean_correct']
        assert abs(float(np.mean(psnr))-summary[name]['psnr_mean_finite_db']) < 1e-6
        assert abs(float(np.mean(ssim))-summary[name]['ssim_mean']) < 1e-6
        checked[name] = {'samples': len(images), 'clean_correct': int(correct.sum()), 'successful_attacks_or_control_errors': successful,
                         'asr_or_control_error_on_clean_correct': successful/int(correct.sum()),
                         'author_render_max_abs_error': max(errors), 'all_saved_predictions_replayed': True,
                         'is_adversarial_attack': kind != 'resample_control', 'attack_file_sha256': sha256_file(run/f'{name}.pt')}
        print('VERIFIED '+name+' '+str(checked[name]), flush=True)
    if cfg['dataset'].get('partition'):
        partition = json.loads(resolve_path(cfg['dataset']['partition']).read_text(encoding='utf-8'))
        assert not set(clean['ids']) & set(partition['calibration_ids'])
    result = {'status': 'passed', 'run_dir': str(run), 'methods': checked,
              'evaluation_images': len(clean['ids']), 'attack_outputs_checked': len(clean['ids'])*len(checked),
              'dataset_and_classifier_binding_verified': True, 'execution_source_hashes_verified': True,
              'method_scope': 'classifier attacks / resampling control, no adaptive-detector validation',
              'verification_script_sha256': sha256_file(Path(__file__))}
    save_json(run/'independent_verification.json', result)
    print('VERIFICATION_COMPLETE='+str(run), flush=True)


if __name__ == '__main__': main()
