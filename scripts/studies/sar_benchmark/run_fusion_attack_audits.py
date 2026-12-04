"""One-shot current-session continuation after conditional fusion repeats."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from advdetect.utils.artifacts import save_json
from advdetect.utils.config import resolve_path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);args=parser.parse_args()
    directory=resolve_path(args.run_dir);env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
    print('WAITING_FOR_CANONICAL_FUSION='+str(directory),flush=True)
    while True:
        status=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))['status']
        if status=='complete':
            break
        if status=='failed':
            raise RuntimeError('Complete canonical repeats before the additional audit')
        time.sleep(10)
    children=json.loads((directory/'children.json').read_text(encoding='utf-8'))
    records=[]
    try:
        for child in children:
            path=resolve_path(child['directory'])
            command=[sys.executable,str(ROOT/'scripts/studies/sar_benchmark/audit_fusion_raw_attack.py'),'--run-dir',str(path)]
            with (path/'raw_constraint_console.log').open('a',encoding='utf-8',buffering=1) as log:
                for suffix in [[],['--verify-only']]:
                    result=subprocess.run(command+suffix,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    if result.returncode and not suffix:
                        # Preserve the original failure; this independent helper
                        # requires every cache, replays original batch contexts,
                        # and rejects any changed class or threshold decision.
                        result=subprocess.run([sys.executable,str(ROOT/'scripts/studies/sar_benchmark/complete_raw_union.py'),
                                               '--run-dir',str(path)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    if result.returncode:
                        raise RuntimeError(f'Raw constraint audit/replay failed: seed {child["seed"]}')
            metric=json.loads((path/'adaptive_raw_constraint_union_metrics.json').read_text(encoding='utf-8'))
            records.append({'seed':child['seed'],'directory':str(path),'joint_bypass_clean_correct':metric['joint_bypass_clean_correct'],
                            'auroc_all':metric['auroc_all'],'initially_unresolved':metric['initially_unresolved'],
                            'canonical_accepted_errors':metric['canonical_accepted_errors'],
                            'union_accepted_errors':metric['union_accepted_errors']})
            save_json(directory/'raw_attack_audit_state.json',{'status':'running','children':records})
            print('RAW_AUDIT_FINISH seed='+str(child['seed']),flush=True)
            result=subprocess.run([sys.executable,str(ROOT/'scripts/studies/sar_benchmark/render_fusion.py'),'--run-dir',str(path)],
                                  cwd=ROOT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode:
                raise RuntimeError('Raw audit report rendering failed')
        rates=[r['joint_bypass_clean_correct'] for r in records]
        auc=[r['auroc_all'] for r in records]
        save_json(directory/'raw_attack_audit_state.json',{'status':'complete','children':records,
                  'joint_bypass_clean_correct_mean':float(np.mean(rates)),'joint_bypass_clean_correct_std':float(np.std(rates,ddof=1)),
                  'auroc_all_mean':float(np.mean(auc)),'auroc_all_std':float(np.std(auc,ddof=1)),
                  'interpretation':'Stronger attack union on QF only; detector/normal calibration/thresholds unchanged'})
        print('RAW_ATTACK_AUDITS_COMPLETE='+str(directory),flush=True)
    except BaseException as error:
        save_json(directory/'raw_attack_audit_state.json',{'status':'failed','error':repr(error),'children':records});raise


if __name__=='__main__':
    main()
