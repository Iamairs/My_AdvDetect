"""Evaluate a fixed rank-fusion candidate with independent normal-only roles."""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch
from torch.utils.data import Subset
from advdetect.utils.artifacts import choose_device,create_run,finish_run,save_json,seed_everything,sha256_file,stable_hash
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import stack_data,stratified_take
from research.r015_sar_benchmark.experiment import (prepare,atomic_save,collect,score_and_calibrate,
    standard_evaluation,adaptive_evaluation,natural_evaluation,cost_evaluation)
from research.r015_sar_benchmark.fusion import CSRDQuantileFusion
from research.r015_sar_benchmark.robust_anchor import RobustReferenceConfidence
from scripts.studies.sar_benchmark.resume_robust import prime_budget


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/experiments/studies/sar_benchmark/mstar_quantile_fusion.yaml')
    parser.add_argument('--run-dir');args=parser.parse_args()
    cfg=load_config(args.config)
    directory=resolve_path(args.run_dir) if args.run_dir else create_run(cfg,'mstar-quantile-fusion')
    if args.run_dir and load_config(directory/'config.yaml')!=cfg:
        raise ValueError('Frozen fusion config changed')
    print('RUN_DIRECTORY='+str(directory),flush=True)
    seed_everything(cfg['seed']);torch.set_num_threads(cfg['cpu_threads']);device=choose_device(cfg['device'])
    try:
        data,sources,manifest,_,metadata=prepare(cfg,directory,device)
        original_cal=data['target_calibration']
        if not 0<cfg['fusion']['normalization_size']<len(original_cal):
            raise ValueError('Reserve nonempty, disjoint normal mapping-fit and threshold sets')
        _,labels,_=stack_data(original_cal)
        positions=stratified_take(labels,cfg['fusion']['normalization_size'],cfg['fusion']['split_seed'])
        position_set=set(positions)
        fit_ids=[original_cal.indices[i] for i in positions]
        threshold_ids=[identity for i,identity in enumerate(original_cal.indices) if i not in position_set]
        if set(fit_ids)&set(threshold_ids) or len(fit_ids)+len(threshold_ids)!=len(original_cal):
            raise AssertionError('Fusion normal role overlap or loss')
        data['normalization_fit']=Subset(original_cal.dataset,fit_ids)
        data['target_calibration']=Subset(original_cal.dataset,threshold_ids)
        manifest['ids'].update(normalization_fit=fit_ids,target_calibration=threshold_ids)
        manifest['counts'].update(normalization_fit=len(fit_ids),target_calibration=len(threshold_ids))
        manifest['roles'].update(normalization_fit='normal_only_15degree_rank_fit; disjoint_from_final_threshold_and_evaluation',
                                 target_calibration='remaining_15degree_normal_threshold_only')
        save_json(directory/'data_manifest.json',manifest)
        audit=json.loads((directory/'data_audit.json').read_text(encoding='utf-8'))
        audit['data_manifest_sha256']=stable_hash(manifest)
        audit['fusion_normal_role_intersection']=len(set(fit_ids)&set(threshold_ids))
        save_json(directory/'data_audit.json',audit)
        source=resolve_path(cfg['fusion']['source_robust_run'])
        baseline=resolve_path(cfg['fusion']['baseline_run']) if cfg['fusion'].get('baseline_run') else None
        baseline_hash=sha256_file(baseline/'frozen_detectors.pt') if baseline else None
        source_hash=sha256_file(source/'frozen_detectors.pt')
        frozen_path=directory/'frozen_detectors.pt'
        if frozen_path.is_file():
            saved=torch.load(frozen_path,map_location=device,weights_only=False)
            if saved['source_sha256']!=source_hash or saved['config_sha256']!=stable_hash(cfg):
                raise ValueError('Frozen fusion source/config changed')
            if saved.get('base_source_sha256')!=baseline_hash:
                raise ValueError('Frozen baseline reference fit changed')
            methods=saved['methods']
        else:
            saved=torch.load(source/'frozen_detectors.pt',map_location=device,weights_only=False)
            base,confidence=saved['methods']['CSRD'],saved['methods']['RA_Confidence']
            if baseline is not None:
                base=torch.load(baseline/'frozen_detectors.pt',map_location=device,weights_only=False)['methods']['CSRD']
                confidence=RobustReferenceConfidence(base.model,confidence.anchor).eval().requires_grad_(False)
            images,_,_=stack_data(data['normalization_fit'])
            _,s=collect(base,images,device);_,p=collect(confidence,images,device)
            fused=CSRDQuantileFusion(base,confidence.anchor,s,p).to(device).eval().requires_grad_(False)
            methods={'CSRD':base,'RA_Confidence':confidence,'CSRD_QF':fused}
            atomic_save({'methods':methods,'config_sha256':stable_hash(cfg),'classifier_sha256':metadata['sha256'],
                         'source_sha256':source_hash,'base_source_sha256':baseline_hash,
                         'normalization_ids':fit_ids,'threshold_ids':threshold_ids},frozen_path)
        del saved
        primary=methods['CSRD'].model
        for path in ((baseline or source)/'attacks').glob('*.pt'):
            destination=directory/'attacks'/path.name
            destination.parent.mkdir(exist_ok=True)
            if not destination.is_file():
                shutil.copyfile(path,destination)
        prime_budget(methods,stack_data(data['target_calibration'])[0][:1].to(device),cfg['fusion']['solver_max_iter'])
        normal,thresholds=score_and_calibrate(cfg,directory,methods,data,device)
        standard_evaluation(cfg,directory,methods,data,device,primary,metadata,normal,thresholds)
        adaptive_evaluation(cfg,directory,methods,data,device,normal,thresholds)
        natural_evaluation(cfg,directory,methods,data,sources,device,thresholds)
        cost_evaluation(cfg,directory,methods,data,device,primary)
        from research.r015_sar_benchmark.reporting import report_fusion
        report_fusion(cfg,directory,methods,data,device)
        finish_run(directory,'complete');print('FUSION_COMPLETE='+str(directory),flush=True)
    except BaseException as error:
        finish_run(directory,'failed',error=repr(error));raise


if __name__=='__main__':
    main()
