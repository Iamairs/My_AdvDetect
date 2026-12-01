"""冻结开发图上的推理成本；应在其余GPU任务结束后单独运行。"""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from research.r007_saliency_evidence import SaliencyEvidenceDetector
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r009_robust_support import RobustFeatureSupport
from research.r008_robust_anchor.detector import class_margin
from scripts.common.fetch_robust_anchor import load_anchor


def run(source,directory,config):
    exp=Experiment(config,directory);cfg=config['robust_support_study']
    saved=torch.load(source/'support_state.pt',map_location='cpu',weights_only=True)
    if saved['binding']!=exp.binding:raise ValueError('Support binding changed')
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Source changed: '+name)
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Anchor weight changed')
    previous=resolve_path(config['robust_anchor_study']['source_saliency_run'])
    lr=load_verified_legacy_lr(exp,config,previous)
    sal=SaliencyEvidenceDetector(exp.model,config['saliency_evidence']).to(exp.device)
    sal.restore(torch.load(previous/'saliency_state.pt',map_location='cpu',weights_only=True)['state'])
    method=RobustFeatureSupport(exp.model,load_anchor(config).to(exp.device),10,cfg['feature_module'],cfg['shrinkage']).to(exp.device)
    method.restore(saved['state'])
    data=torch.load(previous/'evaluation_inputs.pt',map_location='cpu',weights_only=True)['test']['images'][:16].to(exp.device)
    def anchor_only(x):
        return -class_margin(method.anchor(x),exp.model(x).argmax(1))
    with torch.no_grad():torch.testing.assert_close(anchor_only(data),method.score(data,mode='anchor_margin'))
    cases={'classifier':lambda x:exp.model(x),'lr_detector':lambda x:lr.score(x),
        'saliency_full':lambda x:sal.score(x,mode='full'),
        'anchor_margin':anchor_only,
        'support_relative':lambda x:method.score(x,mode='relative'),
        'support_fusion':lambda x:method.score(x,mode='fusion_relative')}
    def synchronize():
        if exp.device.type=='cuda':torch.cuda.synchronize(exp.device)
    results={}
    with torch.no_grad():
        for size in [1,16]:
            for name,operation in cases.items():
                image=data[:size]
                for _ in range(10):operation(image)
                synchronize();timings=[]
                if exp.device.type=='cuda':torch.cuda.reset_peak_memory_stats(exp.device)
                for _ in range(40):
                    synchronize();begin=time.perf_counter();operation(image);synchronize()
                    timings.append((time.perf_counter()-begin)*1000)
                results[f'{name}/batch{size}']={'batch_size':size,'repetitions':40,
                    'mean_ms_batch':float(np.mean(timings)),'p50_ms_batch':float(np.median(timings)),
                    'p90_ms_batch':float(np.quantile(timings,.9)),'mean_ms_image':float(np.mean(timings)/size),
                    'peak_allocated_bytes_all_loaded_models':int(torch.cuda.max_memory_allocated(exp.device)) if exp.device.type=='cuda' else None}
    parameter_bytes={name:sum(p.numel()*p.element_size() for p in module.parameters()) for name,module in [
        ('classifier',exp.model),('lr_regressor',lr.regressor),('anchor',method.anchor)]}
    result={'source':str(source),'device':str(exp.device),'costs':results,'parameter_bytes':parameter_bytes,
        'scope':'deployment scoring at actual argmax; input transfer excluded; no attack; all models stay loaded',
        'anchor_path':'direct two-model margin path; verified equal to generic support anchor score',
        'warning':'timing requires otherwise idle GPU; peak memory includes other loaded methods and cannot compare standalone method memory'}
    save_json(directory/'costs.json',result);save_json(source/'costs.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml')
    directory=create_run(config,'robust-support-cost')
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
