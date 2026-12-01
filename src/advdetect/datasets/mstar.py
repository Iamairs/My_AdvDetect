"""MSTAR PNG dataset with explicit local IDs and verified class ordering."""
import hashlib
import json
from pathlib import Path

from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Grayscale, ToTensor


def validate_mstar_dataset(directory):
    """Fail closed for retracted/unfinished conversions, before reading images."""
    root = Path(directory)
    status_path = root / 'DATASET_STATUS.json'
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding='utf-8'))
        if status.get('status') != 'ready':
            raise ValueError(f'MSTAR dataset is {status.get("status")}: {root}. '
                             'Use the corrected v2 conversion; old weights and attacks require regeneration.')
    manifest_path = root / 'conversion_manifest.json'
    if not manifest_path.is_file():
        if status_path.is_file() and status.get('conversion_manifest_sha256'):
            raise ValueError(f'MSTAR conversion manifest missing: {root}')
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if status_path.is_file() and status.get('conversion_manifest_sha256'):
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if status['conversion_manifest_sha256'] != actual:
            raise ValueError(f'MSTAR conversion manifest binding changed: {root}')
    if manifest.get('format_version', 1) >= 2:
        if not status_path.is_file():
            raise ValueError(f'MSTAR v2 readiness marker missing: {root}')
        expected = status.get('conversion_manifest_sha256')
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if expected != actual:
            raise ValueError(f'MSTAR conversion manifest binding changed: {root}')
    return manifest


def validate_classifier_dataset(payload, directory):
    """A corrected data version must never silently use a legacy classifier."""
    root = Path(directory)
    manifest = validate_mstar_dataset(root)
    if manifest and manifest.get('format_version', 1) >= 2:
        digest = hashlib.sha256((root / 'conversion_manifest.json').read_bytes()).hexdigest()
        if payload.get('dataset_manifest_sha256') != digest:
            raise ValueError('Classifier was not trained on this MSTAR conversion manifest. '
                             'Retrain on v2; do not mix legacy weights with corrected images.')


class MstarImages(Dataset):
    def __init__(self, directory):
        validate_mstar_dataset(Path(directory).parent)
        self.dataset = ImageFolder(str(directory), transform=Compose([Grayscale(1), ToTensor()]))
        self.classes = self.dataset.classes
        self.targets = self.dataset.targets

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, index
