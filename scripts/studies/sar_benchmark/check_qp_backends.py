"""Compare optimizer values/gradients on actual frozen MSTAR feature QPs."""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import numpy as np
import torch
from advdetect.optimization.simplex import FixedSimplexQP,simplex_value
from advdetect.utils.artifacts import save_json,sha256_file
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import load_data,stack_data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',required=True)
    args=parser.parse_args()
    directory=resolve_path(args.run_dir)
    cfg=load_config(directory/'config.yaml')
    torch.set_num_threads(1)
    data,_,_=load_data(cfg)
    images,_,ids=stack_data(data['source_calibration'])
    saved=torch.load(directory/'frozen_detectors.pt',map_location='cpu',weights_only=False)
    detector=saved['methods']['CSRD']
    x=images[:16].requires_grad_(True)
    logits,z=detector.detector.features(x)
    classes=logits.argmax(1).detach()
    a,b,c=detector.detector.objective(z,classes,return_terms=True)
    all_gram=next(iter(detector.detector._grams.values()))[0]
    backend=FixedSimplexQP(all_gram)
    original=simplex_value(a,b,c,10000,1e-7)
    accelerated=backend.value(a,b,c,classes)
    baseline_grad=torch.autograd.grad(original[0].sum(),x,retain_graph=True)[0]
    actual_grad=torch.autograd.grad(accelerated[0].sum(),x)[0]
    differences=(original[0]-accelerated[0]).abs()
    relative=float((baseline_grad-actual_grad).norm()/baseline_grad.norm().clamp_min(1e-12))
    if float(differences.max())>2e-4 or relative>0.005:
        raise AssertionError(f'Real-feature QP mismatch: value={float(differences.max())}, gradient={relative}')
    timings={}
    for name in ('projected','osqp'):
        values=[]
        for _ in range(4):
            started=time.perf_counter()
            if name=='projected':
                simplex_value(a.detach(),b.detach(),c.detach(),2000,1e-4)
            else:
                backend.value(a.detach(),b.detach(),c.detach(),classes)
            values.append(time.perf_counter()-started)
        timings[name+'_median_seconds_per_batch16']=float(np.median(values[1:]))
    output={'device':'CPU_single_thread_QP_only_not_end_to_end_GPU_cost','source_role':'17degree_source_calibration',
            'ids':ids[:16].tolist(),'frozen_detector_sha256':sha256_file(directory/'frozen_detectors.pt'),
            'objective_max_abs_error':float(differences.max()),'input_gradient_relative_l2_error':relative,
            'projected_max_fw_gap':float(original[2].max()),'osqp_max_fw_gap':float(accelerated[2].max()),**timings}
    save_json(directory/'qp_backend_numerical_audit.json',output)
    print(output,flush=True)


if __name__=='__main__':
    main()
