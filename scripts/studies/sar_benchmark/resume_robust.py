"""Finish a frozen robust run after a strict OSQP iteration-cap failure."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import osqp
import torch
from advdetect.utils.artifacts import choose_device,save_json,finish_run,sha256_file
from advdetect.utils.config import resolve_path,load_config
from advdetect.optimization.simplex import FixedSimplexQP
from research.r015_sar_benchmark.core import load_data,CSRDAdapter,stack_data
from research.r015_sar_benchmark.experiment import natural_evaluation,cost_evaluation
from research.r015_sar_benchmark.reporting import report_robust


def prime_budget(methods,image,limit):
    for detector in methods.values():
        if not isinstance(detector,CSRDAdapter):
            continue
        with torch.no_grad():
            logits,z=detector.detector.features(image)
            detector.detector.objective(z,logits.argmax(1),return_terms=True)
        key=next(iter(detector.detector._grams))
        detector.qp_backend=FixedSimplexQP(detector.detector._grams[key][0])
        for solver in detector.qp_backend.solvers:
            solver.update_settings(max_iter=int(limit))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();directory=resolve_path(args.run_dir)
    config=load_config(directory/'config.yaml')
    for relative,digest in json.loads((directory/'training_implementation.json').read_text(encoding='utf-8')).items():
        if sha256_file(ROOT/relative)!=digest:
            raise AssertionError('Training implementation changed: '+relative)
    device=choose_device(config['device']);torch.set_num_threads(config['cpu_threads'])
    data,sources,_=load_data(config)
    methods=torch.load(directory/'frozen_detectors.pt',map_location=device,weights_only=False)['methods']
    thresholds=json.loads((directory/'thresholds.json').read_text(encoding='utf-8'))
    metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    metadata.setdefault('resume_history',[]).append({k:metadata[k] for k in ['status','error'] if k in metadata})
    metadata.pop('error',None);metadata['status']='running';save_json(directory/'metadata.json',metadata)
    caps=load_config('configs/experiments/studies/sar_benchmark/solver_recovery.yaml')['osqp_max_iter']
    image=stack_data(data['target_calibration'])[0][:1].to(device)
    journal=[]
    try:
        for limit in caps:
            prime_budget(methods,image,limit)
            event={'stage':'remaining_natural_cost_report','max_iter':limit,'status':'running',
                   'unchanged':'model/encoder/normalizer/reference/score/threshold/gradient; only OSQP iteration cap'}
            journal.append(event);save_json(directory/'post_training_numerical_recovery.json',journal)
            try:
                natural_evaluation(config,directory,methods,data,sources,device,thresholds)
                cost_evaluation(config,directory,methods,data,device,methods['CSRD'].model)
                report_robust(config,directory,methods,data,device)
            except osqp.OSQPException as error:
                event['status']='failed';event['error']=repr(error)
                save_json(directory/'post_training_numerical_recovery.json',journal)
                if error.args!=(2,):
                    raise
            else:
                event['status']='complete';save_json(directory/'post_training_numerical_recovery.json',journal)
                finish_run(directory,'complete');print('RECOVERED='+str(directory),flush=True)
                return
        raise RuntimeError('Strict convergence status remains unresolved')
    except BaseException as error:
        finish_run(directory,'failed',error=repr(error));raise


if __name__=='__main__':
    main()
