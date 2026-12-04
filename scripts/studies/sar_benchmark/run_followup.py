"""Current-session continuation: wait for suite, audit it, run one optimization."""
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
from advdetect.utils.artifacts import save_json
from advdetect.utils.config import resolve_path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suite',required=True)
    args=parser.parse_args()
    suite=resolve_path(args.suite)
    env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
    print('WAITING_FOR_SUITE='+str(suite),flush=True)
    while True:
        metadata=json.loads((suite/'metadata.json').read_text(encoding='utf-8'))
        if metadata['status']=='complete':
            break
        if metadata['status']=='failed':
            raise RuntimeError('Baseline suite failed; fix/resume it before the follow-up')
        time.sleep(10)
    for script in ('finalize_suite.py','verify_results.py'):
        command=[sys.executable,str(ROOT/'scripts/studies/sar_benchmark'/script),'--run-dir',str(suite)]
        result=subprocess.run(command,cwd=ROOT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:
            raise SystemExit(result.returncode)
    state={'baseline_suite':str(suite),'status':'running_robust_reference','directory':None}
    save_json(suite/'followup.json',state)
    command=[sys.executable,str(ROOT/'scripts/studies/sar_benchmark/run_robust_anchor.py')]
    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding='utf-8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    with (suite/'robust_followup_console.log').open('w',encoding='utf-8',buffering=1) as log:
        for line in process.stdout:
            log.write(line);print(line,end='',flush=True)
            if line.startswith('RUN_DIRECTORY='):
                state['directory']=line.split('=',1)[1].strip();save_json(suite/'followup.json',state)
    status=process.wait()
    state['status']='complete' if status==0 else 'failed';state['exit_code']=status
    save_json(suite/'followup.json',state)
    if status:
        raise SystemExit(status)
    result=subprocess.run([sys.executable,str(ROOT/'scripts/studies/sar_benchmark/verify_results.py'),
                           '--run-dir',state['directory']],cwd=ROOT,env=env,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:
        raise SystemExit(result.returncode)
    print('FOLLOWUP_COMPLETE='+state['directory'],flush=True)


if __name__=='__main__':
    main()
