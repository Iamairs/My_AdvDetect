"""Recover strict OSQP status=2 by more iterations, never looser tolerance."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import osqp
import torch

from advdetect.optimization.simplex import FixedSimplexQP
from advdetect.utils.artifacts import save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from .core import stack_data
from .experiment import ablation_evaluation


def ablation_with_recovery(config, directory, ablations, data, device):
    try:
        return ablation_evaluation(config, directory, ablations, data, device)
    except osqp.OSQPException as error:
        if error.args != (2,):
            raise
        original_error = repr(error)
    settings_path=resolve_path('configs/experiments/studies/sar_benchmark/solver_recovery.yaml')
    settings=load_config(settings_path)
    path=directory/'solver_recovery.json'
    journal=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
    image=stack_data(data['target_calibration'])[0][:1].to(device)
    for limit in settings['osqp_max_iter']:
        names=[]
        for name,detector in ablations.items():
            if (directory/'scores'/f'ablation_{name}.pt').is_file():
                continue
            # Construct the unchanged factorization without first solving at
            # its default cap. Input-dependent coefficients remain unaltered.
            with torch.no_grad():
                logits,z=detector.detector.features(image)
                detector.detector.objective(z,logits.argmax(1),return_terms=True)
            key=next(iter(detector.detector._grams))
            detector.qp_backend=FixedSimplexQP(detector.detector._grams[key][0])
            for solver in detector.qp_backend.solvers:
                solver.update_settings(max_iter=int(limit))
            names.append(name)
        event={'time_utc':datetime.now(timezone.utc).isoformat(),'stage':'ablation',
               'trigger':original_error,'max_iter':int(limit),'methods_recomputed':names,
               'settings_sha256':sha256_file(settings_path),'status':'running',
               'unchanged':'QP objective, eps_abs=eps_rel=1e-8, final FW-gap tolerance, features and references'}
        journal.append(event);save_json(path,journal)
        print(f'NUMERICAL_RECOVERY ablation max_iter={limit} methods={names}',flush=True)
        try:
            result=ablation_evaluation(config,directory,ablations,data,device)
        except osqp.OSQPException as error:
            event['status']='failed';event['error']=repr(error);save_json(path,journal)
            if error.args != (2,):
                raise
            original_error=repr(error)
        else:
            event['status']='complete';save_json(path,journal)
            return result
    raise RuntimeError('OSQP strict convergence status unresolved after predeclared recovery caps')
