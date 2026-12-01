"""用新CPU进程重放诊断候选，并核对图像身份、预算、预测和权重哈希。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from advdetect.datasets.cifar import build_data
from advdetect.models.classifier import load_classifier
from advdetect.utils.artifacts import save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path


def audit(directory):
    config = load_config(directory / 'config.yaml')
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    rows = json.loads((directory / 'per_sample.json').read_text(encoding='utf-8'))
    batches = torch.load(directory / 'candidates.pt', map_location='cpu', weights_only=True)
    if sha256_file(resolve_path(config['model']['checkpoint'])) != summary['classifier_sha256']:
        raise ValueError('Wrong classifier checkpoint')
    torch.set_num_threads(int(config['cpu_threads']))
    model, _ = load_classifier(config, torch.device('cpu'))
    data, _ = build_data(config)
    source = data[config['probe']['split']]
    ids = torch.cat([b['ids'] for b in batches]).tolist()
    assert ids == source.indices == [r['id'] for r in rows]
    assert len(ids) == len(set(ids)) == summary['sample_count']
    found, correct, delta_max, logit_error = 0, 0, 0.0, 0.0
    row_offset = 0
    with torch.no_grad():
        for batch in batches:
            x = batch['originals']
            for i, sample_id in enumerate(batch['ids'].tolist()):
                expected_x, expected_y = source.source[sample_id]
                assert torch.equal(x[i], expected_x)
                assert int(batch['labels'][i]) == int(expected_y)
            original_logits = model(x)
            clean = original_logits.argmax(1)
            torch.testing.assert_close(clean, batch['original_logits'].argmax(1))
            correct += int(clean.eq(batch['labels']).sum())
            predictions = []
            for restart, candidate in enumerate(batch['candidates']):
                assert candidate.min() >= 0 and candidate.max() <= 1
                delta = float((candidate.double() - x.double()).abs().max())
                delta_max = max(delta_max, delta)
                assert delta <= float(config['probe']['attack']['epsilon'])
                logits = model(candidate)
                pred = logits.argmax(1)
                torch.testing.assert_close(pred, batch['candidate_logits'][restart].argmax(1))
                logit_error = max(logit_error, float((logits - batch['candidate_logits'][restart]).abs().max()))
                predictions.append(pred)
            changed = torch.stack(predictions).ne(clean[None]).any(0)
            found += int(changed.sum())
            assert changed.tolist() == [r['found_prediction_change'] for r in rows[row_offset:row_offset + len(x)]]
            row_offset += len(x)
    assert found == summary['found_prediction_change']
    assert correct == summary['clean_correct']
    result = {'passed': True, 'device': 'cpu', 'sample_count': len(ids),
              'clean_correct': correct, 'found_prediction_change': found,
              'max_linf': delta_max, 'max_candidate_logit_difference_cpu_gpu': logit_error,
              'audit_script_sha256': sha256_file(Path(__file__)),
              'scope': 'new CPU process replay; not a second attack or robustness certificate'}
    save_json(directory / 'cpu_audit.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    audit(resolve_path(parser.parse_args().run))
