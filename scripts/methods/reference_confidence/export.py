"""独立确认通过后导出最小工程检测器，并核对真实分数和输入梯度。"""
from pathlib import Path
import argparse
import inspect
import json
import sys
from contextlib import contextmanager
import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.detectors.proposed.reference_confidence import ReferenceConfidenceDetector
from advdetect.models import load_classifier
from advdetect.utils.config import load_config, resolve_path
from advdetect.utils.artifacts import sha256_file, save_json
from advdetect.models.robust_reference import load_reference as load_anchor

IMPLEMENTATION = ROOT / 'src/advdetect/detectors/proposed/reference_confidence.py'


@contextmanager
def deterministic_gradient_validation():
    """仅用于导数等价验证，退出后恢复原后端；不更改攻击/部署设置。"""
    deterministic=torch.backends.cudnn.deterministic;benchmark=torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        yield
    finally:
        torch.backends.cudnn.deterministic=deterministic;torch.backends.cudnn.benchmark=benchmark


def load_export(path, device):
    saved = torch.load(resolve_path(path), map_location='cpu', weights_only=True)
    if saved['format'] != 'advdetect_reference_confidence_v1':
        raise ValueError('Unknown export format')
    config = saved['config']; identity = saved['identity']
    for path, expected in [
        (resolve_path(config['model']['checkpoint']), identity['classifier_sha256']),
        (resolve_path(config['anchor']['checkpoint']), identity['anchor_sha256']),
        (ROOT / 'src/advdetect/models/backbones.py', identity['classifier_code_sha256']),
        (IMPLEMENTATION, identity['detector_code_sha256']),
    ]:
        if sha256_file(path) != expected:
            raise ValueError('Export asset/code identity differs: ' + str(path))
    model, _ = load_classifier(config, device); reference = load_anchor(config).to(device)
    if sha256_file(Path(inspect.getsourcefile(type(reference)))) != identity['external_architecture_sha256']:
        raise ValueError('External architecture source changed')
    state = saved['state']
    detector = ReferenceConfidenceDetector(model, reference, state['dimension'], state['classes'], state['feature_module']).to(device)
    detector.restore(state)
    return detector, float(saved['threshold']), saved


def main():
    from scripts.studies.conditional_innovation.run_stream_confirmation import setup
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/detectors/proposed/reference_confidence/cifar10.yaml')
    args = parser.parse_args(); options = load_config(args.config)['reference_confidence']
    source = resolve_path(options['confirmation_run']); output = resolve_path(options['checkpoint'])
    if output.exists():
        raise FileExistsError('Choose a new immutable export filename: ' + str(output))
    temporary = output.with_suffix('.pending.pt')
    if temporary.exists():
        raise FileExistsError('Review the previous incomplete export: ' + str(temporary))
    if json.loads((source / 'metadata.json').read_text(encoding='utf-8'))['status'] != 'complete':
        raise ValueError('Independent confirmation is not complete')
    audit = json.loads((source / 'independent_audit.json').read_text(encoding='utf-8'))
    if audit['phase'] != 'independent_confirmation64' or any(v['recorded'] != v['verified'] for v in audit['methods'].values()):
        raise ValueError('Independent audit incomplete')
    config = load_config(source / 'config.yaml'); exp, family = setup(config, source)
    method = family.detector
    detector = ReferenceConfidenceDetector(exp.model, method.anchor, method.dimension, method.classes, method.feature_module).to(exp.device)
    state = detector.state()
    for name in ('feature_mean', 'feature_std', 'coefficient', 'logit_mean'):
        state['buffers'][name] = getattr(method, name).detach().cpu().clone()
    state['buffers']['component_mean'] = family.controls.mean.cpu().clone()
    state['buffers']['component_std'] = family.controls.std.cpu().clone()
    detector.restore(state)
    normal = torch.load(source / 'normal_data.pt', map_location='cpu', weights_only=False)  # Own NumPy run archive.
    pool = torch.load(source / 'common_pool.pt', map_location='cpu', weights_only=False)
    blocks = [normal['calibration_images'], normal['images'], normal['adversarial_images'], pool['originals']]
    if (source / 'ordinary_autoattack.pt').is_file():
        blocks.append(torch.load(source / 'ordinary_autoattack.pt', weights_only=True, map_location='cpu')['images'])
    mode = 'simple_confidence_max'; score_delta = 0.; count = 0
    with torch.no_grad():
        for images in blocks:
            for begin in range(0, len(images), 16):
                x = images[begin:begin + 16].to(exp.device)
                old = family.evaluate(x, [mode])[1][mode]; new = detector.score(x)
                torch.testing.assert_close(new, old, rtol=0, atol=0)
                score_delta = max(score_delta, float((new - old).abs().max())); count += len(x)
        # Preserve the exact batch context of the deployed attack witnesses.
        for key, capture in pool['captures'].items():
            if key.endswith('/' + mode):
                x = capture['images'].to(exp.device)
                torch.testing.assert_close(detector.score(x), family.evaluate(x, [mode])[1][mode], rtol=0, atol=0)
    gradients = []
    original_backend={'deterministic':torch.backends.cudnn.deterministic,'benchmark':torch.backends.cudnn.benchmark}
    with deterministic_gradient_validation():
        for classes in (None, (exp.model(pool['originals'][:1].to(exp.device)).argmax(1) + 1) % method.classes):
            x = pool['originals'][:1].to(exp.device).requires_grad_()
            old = family.evaluate(x, [mode], classes)[1][mode]; new = detector.score(x, classes)
            a = torch.autograd.grad(old.sum(), x)[0]; b = torch.autograd.grad(new.sum(), x)[0]
            torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-7)
            gradients.append(float((a - b).abs().max()))
    origin = json.loads((source / 'frozen_setup.json').read_text(encoding='utf-8'))
    identity = {k: origin['binding'][k] for k in ('classifier_sha256', 'classifier_code_sha256')}
    identity.update(anchor_sha256=sha256_file(resolve_path(config['anchor']['checkpoint'])),
        detector_code_sha256=sha256_file(IMPLEMENTATION), external_architecture_sha256=audit['external_architecture_sha256'])
    payload = {'format': 'advdetect_reference_confidence_v1', 'state': detector.state(),
        'threshold': json.loads((source / 'calibration.json').read_text(encoding='utf-8'))[mode]['threshold'],
        'config': {'model': config['model'], 'anchor': config['anchor']}, 'identity': identity,
        'source': str(source), 'audit_sha256': sha256_file(source / 'independent_audit.json'),
        'resource_note': 'Public adversarially trained Sehwag2021Proxy_R18 used 10M synthetic images.'}
    output.parent.mkdir(parents=True, exist_ok=True); torch.save(payload, temporary)
    # The actual serving loader must also accept the exported state.
    loaded, threshold, _ = load_export(temporary, torch.device('cpu'))
    with torch.no_grad():
        if not torch.isfinite(loaded.score(pool['originals'][:1])).all() or not np.isfinite(threshold):
            raise ValueError('Export reload failed')
    # Validate the actual serving loader and its pinned architecture on the experiment device.
    loaded=loaded.to(exp.device);loader_count=0
    with torch.no_grad():
        for images in blocks:
            for begin in range(0,len(images),16):
                x=images[begin:begin+16].to(exp.device)
                expected=family.evaluate(x,[mode])[1][mode];actual=loaded.score(x)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                loader_count+=len(x)
        for key,capture in pool['captures'].items():
            if key.endswith('/'+mode):
                x=capture['images'].to(exp.device)
                torch.testing.assert_close(loaded.score(x),family.evaluate(x,[mode])[1][mode],rtol=0,atol=0)
    loader_gradients=[]
    with deterministic_gradient_validation():
        for classes in (None,(exp.model(pool['originals'][:1].to(exp.device)).argmax(1)+1)%method.classes):
            x=pool['originals'][:1].to(exp.device).requires_grad_()
            a=torch.autograd.grad(family.evaluate(x,[mode],classes)[1][mode].sum(),x)[0]
            b=torch.autograd.grad(loaded.score(x,classes).sum(),x)[0]
            torch.testing.assert_close(b,a,rtol=1e-5,atol=1e-7)
            loader_gradients.append(float((a-b).abs().max()))
    if original_backend!={'deterministic':torch.backends.cudnn.deterministic,'benchmark':torch.backends.cudnn.benchmark}:
        raise ValueError('Gradient validation backend settings were not restored')
    if output.exists():
        raise FileExistsError(output)
    temporary.rename(output)
    save_json(source / 'deployment_parity.json', {'checkpoint': str(output), 'images_compared': count,
        'maximum_score_difference': score_delta, 'input_gradient_max_differences': loader_gradients,
        'implementation_input_gradient_max_differences':gradients,'serving_loader_images_compared':loader_count,
        'serving_loader_architecture_source':'third_party/robustbench_reference/resnet.py',
        'gradient_validation_mode':{'cudnn_deterministic':True,'cudnn_benchmark':False,'original_backend':original_backend,'restored':True,
            'scope':'Strict derivative comparison under deterministic diagnostic kernels; ordinary forward parity uses original backend; original attacks unchanged.'},
        'captured_primary_witness_contexts_checked': True, 'checkpoint_sha256': sha256_file(output),
        'export_script_sha256': sha256_file(Path(__file__)),
        'scope': 'Exact FP32 score parity on independent normal/PGD/AA/original blocks and captured contexts; two real input-gradient parity checks.'})
    (source/'deployment_export_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print('EXPORTED_CHECKPOINT=' + str(output))


if __name__ == '__main__':
    main()
