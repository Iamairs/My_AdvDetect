"""当前已验证参照的固定架构加载器；不依赖本机RobustBench安装。"""
from pathlib import Path
import importlib.util
import sys
import torch

from ..utils.config import project_root, resolve_path
from ..utils.artifacts import sha256_file

ARCHITECTURE_SHA256 = 'e29291f5c1c97a823c14c23f67008ed9cedb7eb0a5bad931be9720371bfa2112'
WEIGHT_SHA256 = 'cc35dcef82a738dc40e814a52c84fe98b65c7f54a6dcacad1469cc58eb9d0de8'
PROFILE = {'dataset':'cifar10', 'threat_model':'Linf', 'name':'Sehwag2021Proxy_R18',
           'gdrive_id':'1-ZgoSlD_AMhtXdnUElilxVXnzK2DcHuu'}


def build_reference_architecture():
    source = project_root() / 'third_party/robustbench_reference/resnet.py'
    if sha256_file(source) != ARCHITECTURE_SHA256:
        raise ValueError('Vendored reference source differs from the verified architecture')
    name = '_advdetect_verified_robustbench_resnet'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].ResNet18()


def load_reference(config, *, expected_sha256=None):
    cfg = config['anchor']
    if any(cfg.get(key) != value for key, value in PROFILE.items()):
        raise ValueError('Only the verified CIFAR-10 Linf Sehwag2021Proxy_R18 profile is supported')
    path = resolve_path(cfg['checkpoint'])
    expected = WEIGHT_SHA256 if expected_sha256 is None else expected_sha256
    if sha256_file(path) != expected:
        raise ValueError('Reference weight SHA differs: ' + str(path))
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload.get('state_dict', payload)
    state = {key.removeprefix('module.').removeprefix('model.'): value for key, value in state.items()}
    model = build_reference_architecture()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)
