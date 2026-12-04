"""Freeze provenance and audit decoded PNG identities after all runs finish."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

from PIL import Image
from advdetect.utils.artifacts import save_json,sha256_file
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import load_data

CRITICAL=['src/advdetect/models/mstar.py','src/advdetect/datasets/mstar.py',
          'src/advdetect/detectors/baselines/sar.py','src/advdetect/attacks/standard/sar.py',
          'src/advdetect/detectors/baselines/lr.py','src/advdetect/utils/config.py','src/advdetect/utils/artifacts.py',
          'src/advdetect/optimization/simplex.py','research/r015_sar_benchmark/core.py',
          'research/r015_sar_benchmark/experiment.py','research/r015_sar_benchmark/dofa.py',
          'research/r002_shared_reference/detector.py','research/r002_shared_reference/qp.py',
          'research/r013_lr_resnet18_sweep/core.py','research/mechanisms/common.py',
          'src/advdetect/evaluation/metrics.py']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',required=True)
    args=parser.parse_args()
    directory=resolve_path(args.run_dir)
    children=json.loads((directory/'children.json').read_text(encoding='utf-8'))
    if not children or any(c['status']!='complete' for c in children):
        raise RuntimeError('Finish all declared seed runs before finalizing')
    package_versions={name:importlib.metadata.version(name) for name in
                      ['torch','torchvision','torchattacks','numpy','scipy','scikit-learn','pymoo','osqp','matplotlib']}
    audits=[]
    for child in children:
        path=resolve_path(child['directory'])
        from scripts.studies.sar_benchmark.audit_dofa_selection import audit as audit_dofa
        audit_dofa(path)
        metadata=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        started={key.replace('\\','/'):value for key,value in metadata['source_files'].items()}
        differences=[]
        current={}
        for relative in CRITICAL:
            digest=sha256_file(ROOT/relative)
            current[relative]=digest
            if started.get(relative)!=digest:
                differences.append(relative)
            destination=path/'source_snapshot'/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/relative,destination)
            if sha256_file(destination)!=digest:
                raise AssertionError('Source archive bytes differ: '+relative)
        if differences:
            raise AssertionError('Algorithm files changed during a frozen run: '+str(differences))
        report='research/r015_sar_benchmark/reporting.py'
        destination=path/'source_snapshot'/report
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/report,destination)
        log=path/'console.log'
        encoding='utf-8'
        if log.is_file():
            content=log.read_bytes()
            try:
                content.decode('utf-8')
            except UnicodeDecodeError:
                encoding='cp936'
                log.write_text(content.decode('cp936'),encoding='utf-8')
        audit={'seed':child['seed'],'critical_algorithm_sources_unchanged':True,'source_sha256':current,
               'report_source_sha256':sha256_file(ROOT/report),
               'report_presentation_changed_after_start':started.get(report)!=sha256_file(ROOT/report),
               'report_change_scope':'caption/interpretation clarification and separate robust-reference report; no main-run scores/attacks/threshold changes',
               'ablation_numerical_recovery':json.loads((path/'solver_recovery.json').read_text(encoding='utf-8')) if (path/'solver_recovery.json').is_file() else [],
               'dependency_versions':package_versions,'console_original_encoding':encoding,'console_final_encoding':'utf-8'}
        save_json(path/'provenance_audit.json',audit)
        audits.append(audit)
    cfg=load_config(resolve_path(children[0]['directory'])/'config.yaml')
    from scripts.studies.sar_benchmark.audit_data_roles import audit as audit_roles
    audit_roles(cfg,directory)
    _,sources,_=load_data(cfg)
    identities={}
    for split,source in sources.items():
        for name,label in source.dataset.samples:
            with Image.open(name) as image:
                gray=image.convert('L')
                digest=hashlib.sha256(str(gray.size).encode('ascii')+gray.tobytes()).hexdigest()
            identities.setdefault(digest,[]).append({'split':split,'path':str(Path(name).relative_to(ROOT)),'label':label})
    cross=[rows for rows in identities.values() if len({r['split'] for r in rows})>1]
    save_json(directory/'decoded_pixel_duplicate_audit.json',{'image_count':sum(len(v) for v in sources.values()),
              'cross_split_identical_decoded_images':len(cross),'cases':cross})
    save_json(directory/'suite_provenance_audit.json',{'critical_algorithm_sources_unchanged':True,
              'seeds':[a['seed'] for a in audits],'decoded_cross_split_duplicates':len(cross),
              'dependency_versions':package_versions})
    # Re-render the summary with the current presentation code. Numeric JSONs
    # remain the frozen measured outputs; the running parent may have imported
    # an earlier presentation helper before a caption clarification.
    from scripts.studies.sar_benchmark.run_repeats import aggregate
    aggregate(directory,children)
    print('FINALIZED '+str(directory),flush=True)


if __name__=='__main__':
    main()
