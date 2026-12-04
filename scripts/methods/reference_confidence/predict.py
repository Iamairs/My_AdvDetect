"""对[0,1]的B×3×32×32图像张量评分；不加载训练集或LR。"""
from pathlib import Path
import argparse
import sys
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.utils.config import resolve_path
from advdetect.utils.artifacts import choose_device
from scripts.methods.reference_confidence.export import load_export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/detectors/reference_confidence/cifar10.pt')
    parser.add_argument('--input', required=True, help='Tensor-only torch archive, raw float images in [0,1]')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('Positive batch size required')
    output = resolve_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    images = torch.load(resolve_path(args.input), weights_only=True, map_location='cpu')
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32) or not len(images):
        raise ValueError('Expected nonempty Bx3x32x32 image tensor')
    if not images.is_floating_point() or not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError('Expected finite raw float images in [0,1]')
    device = choose_device(args.device); detector, threshold, _ = load_export(args.checkpoint, device)
    predictions = []; scores = []
    with torch.no_grad():
        for begin in range(0, len(images), args.batch_size):
            details = detector.details(images[begin:begin + args.batch_size].float().to(device))
            predictions.append(details['logits'].argmax(1).cpu()); scores.append(details['score'].cpu())
    scores = torch.cat(scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'predictions': torch.cat(predictions), 'scores': scores,
                'accepted': scores <= threshold, 'threshold': threshold}, output)
    print('PREDICTIONS=' + str(output))


if __name__ == '__main__':
    main()
