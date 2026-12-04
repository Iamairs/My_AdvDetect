"""Archive unchanged algorithm sources and check fixed-encoder repeat scope."""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.artifacts import save_json,sha256_file
from advdetect.utils.config import resolve_path
from scripts.studies.sar_benchmark.run_fusion_repeats import aggregate


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();directory=resolve_path(args.run_dir)
    children=json.loads((directory/'children.json').read_text(encoding='utf-8'))
    if len(children)!=3 or any(c['status']!='complete' for c in children):
        raise RuntimeError('Complete all three conditional repeats')
    critical=['research/r015_sar_benchmark/fusion.py','research/r015_sar_benchmark/robust_anchor.py',
              'research/r015_sar_benchmark/core.py','research/r015_sar_benchmark/experiment.py',
              'research/r002_shared_reference/detector.py','research/r002_shared_reference/qp.py',
              'research/r013_lr_resnet18_sweep/core.py','research/mechanisms/common.py',
              'src/advdetect/optimization/simplex.py','src/advdetect/models/mstar.py',
              'src/advdetect/datasets/mstar.py','src/advdetect/detectors/baselines/sar.py',
              'src/advdetect/evaluation/metrics.py','src/advdetect/utils/artifacts.py','src/advdetect/utils/config.py']
    audits=[];anchor_sources=[]
    for child in children:
        path=resolve_path(child['directory'])
        metadata=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        expected={k.replace('\\','/'):v for k,v in metadata['source_files'].items()}
        hashes={}
        for relative in critical:
            digest=sha256_file(ROOT/relative)
            if digest!=expected[relative]:
                raise AssertionError('Fusion algorithm source changed: '+relative)
            target=path/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/relative,target)
            if sha256_file(target)!=digest:
                raise AssertionError('Archived source bytes differ')
            hashes[relative]=digest
        replay=json.loads((path/'replay_audit.json').read_text(encoding='utf-8'))
        if any(not r['all_predicted_classes_and_threshold_decisions_match'] for r in replay['methods']):
            raise AssertionError('Unverified fusion witnesses')
        # Avoid deserializing models merely to check the immutable source file.
        import yaml
        config=yaml.safe_load((path/'config.yaml').read_text(encoding='utf-8'))
        anchor_source=resolve_path(config['fusion']['source_robust_run'])/'frozen_detectors.pt'
        anchor_sources.append(sha256_file(anchor_source))
        audit={'seed':child['seed'],'critical_algorithm_sources_unchanged_during_run':True,'source_sha256':hashes,
               'witnesses_replayed':sum(r['witnesses_replayed'] for r in replay['methods']),
               'fixed_primary_sha256':replay['classifier_sha256'],'source_anchor_bundle_sha256':anchor_sources[-1]}
        save_json(path/'source_provenance_audit.json',audit);audits.append(audit)
    if len(set(anchor_sources))!=1 or len({a['fixed_primary_sha256'] for a in audits})!=1:
        raise AssertionError('Primary or auxiliary source changed between conditional repeats')
    save_json(directory/'source_provenance_audit.json',{'critical_algorithm_sources_unchanged_during_runs':True,
              'same_primary_and_anchor_between_repeats':True,'source_encoder_training_repeats':1,'children':audits})
    aggregate(directory,children)
    (directory/'figures').mkdir(exist_ok=True)
    print('FUSION_FINALIZED='+str(directory),flush=True)


if __name__=='__main__':
    main()
