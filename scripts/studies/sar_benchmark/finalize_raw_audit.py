"""Archive the executed stronger-attack implementation after independent replay."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.utils.artifacts import save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    directory = resolve_path(args.run_dir)
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    state = read(directory / 'raw_attack_audit_state.json')
    if state['status'] != 'complete' or len(state['children']) != 3:
        raise RuntimeError('Complete the three stronger-attack audits first')
    sources = {
        'scripts/studies/sar_benchmark/audit_fusion_raw_attack.py': 'script_sha256',
        'research/r015_sar_benchmark/raw_attack.py': 'proxy_source_sha256',
        'src/advdetect/attacks/adaptive/streaming.py': 'streaming_attack_source_sha256',
    }
    config_path = 'configs/experiments/studies/sar_benchmark/fusion_raw_attack.yaml'
    records = []
    for child in state['children']:
        path = resolve_path(child['directory'])
        binding = read(path / 'raw_constraint_source.json')
        replay = read(path / 'raw_constraint_replay_audit.json')
        metrics = read(path / 'adaptive_raw_constraint_union_metrics.json')
        if not replay['all_predicted_classes_and_threshold_decisions_match']:
            raise AssertionError('Union decisions not verified')
        if replay['witnesses_replayed'] != metrics['n'] or replay['joint_bypass_clean_correct'] != metrics['joint_bypass_clean_correct']:
            raise AssertionError('Replay count/metric mismatch')
        if metrics['union_accepted_errors'] < metrics['canonical_accepted_errors']:
            raise AssertionError('Union discarded an accepted-error witness')
        if load_config(config_path) != binding['audit_config']:
            raise AssertionError('Audit configuration changed')
        hashes = {}
        for relative, key in sources.items():
            digest = sha256_file(ROOT / relative)
            if digest != binding[key]:
                raise AssertionError('Attack implementation changed: ' + relative)
            hashes[relative] = digest
        hashes[config_path] = sha256_file(ROOT / config_path)
        recovery_path = path / 'raw_union_batch_context_recovery.json'
        if recovery_path.is_file():
            recovery = read(recovery_path)
            relative = 'scripts/studies/sar_benchmark/complete_raw_union.py'
            if sha256_file(ROOT / relative) != recovery['recovery_source_sha256']:
                raise AssertionError('Recovery implementation changed')
            if not recovery['all_classes_and_threshold_decisions_unchanged']:
                raise AssertionError('Recovery affected deployed decisions')
            hashes[relative] = recovery['recovery_source_sha256']
        for relative, digest in hashes.items():
            target = path / 'raw_attack_source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
            if sha256_file(target) != digest:
                raise AssertionError('Source archive copy changed')
        record = {'seed': child['seed'], 'source_sha256': hashes, 'replay': replay,
                  'raw_metric_files_modified': False}
        save_json(path / 'raw_attack_provenance_audit.json', record)
        records.append(record)
    queue_relative = 'scripts/studies/sar_benchmark/run_fusion_attack_audits.py'
    queue_copy = directory / 'raw_attack_queue_history' / 'run_fusion_attack_audits_final.py'
    queue_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / queue_relative, queue_copy)
    save_json(directory / 'raw_attack_provenance_audit.json', {
        'status': 'complete', 'children': records,
        'queue_source_sha256': sha256_file(queue_copy),
        'total_union_witnesses_replayed': sum(r['replay']['witnesses_replayed'] for r in records),
        'executed_supporting_detector_sources': 'source_snapshot in each canonical child',
        'stronger_search_applied_to_candidate_only': True,
    })
    print('RAW_ATTACK_AUDITS_ARCHIVED=' + str(directory), flush=True)


if __name__ == '__main__':
    main()
