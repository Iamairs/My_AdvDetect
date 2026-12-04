"""当前工程候选与完整LR的同机评分耗时；在所有攻击进程结束后运行。"""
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
from advdetect.utils.artifacts import create_run,finish_run,save_json
from scripts.studies.conditional_innovation.run_stream_confirmation import setup
from scripts.methods.reference_confidence.export import load_export


def run(source,directory,config):
    exp,family=setup(config,directory);data=torch.load(source/'inputs.pt',map_location='cpu',weights_only=True)
    images=data['originals'][:16].to(exp.device)
    def sync():
        if exp.device.type=='cuda':torch.cuda.synchronize(exp.device)
    cases={'classifier':lambda x:family.model(x),'lr':lambda x:family.lr.score(x)}
    for name in family.names:
        if name!='lr':cases[name]=lambda x,n=name:family.evaluate(x,[n])[1][n]
    deployed=None
    if (source/'deployment_parity.json').is_file():
        exported=json.loads((source/'deployment_parity.json').read_text(encoding='utf-8'))
        deployed,_,_=load_export(exported['checkpoint'],exp.device)
        cases['deployed_reference_confidence']=deployed.score
    result={}
    with torch.no_grad():
        for size in [1,16]:
            for name,operation in cases.items():
                for _ in range(10):operation(images[:size])
                sync();elapsed=[]
                for _ in range(40):
                    sync();begin=time.perf_counter();operation(images[:size]);sync();elapsed.append((time.perf_counter()-begin)*1000)
                result[f'{name}/batch{size}']={'mean_ms_batch':float(np.mean(elapsed)),'p50_ms_batch':float(np.median(elapsed)),
                    'p90_ms_batch':float(np.quantile(elapsed,.9)),'mean_ms_image':float(np.mean(elapsed)/size),'batch_size':size,'repetitions':40}
    output={'source':str(source),'directory':str(directory),'costs':result,
        'bytes':{'main_classifier_parameters':sum(p.numel()*p.element_size() for p in family.model.parameters()),
            'external_reference_parameters':sum(p.numel()*p.element_size() for p in family.detector.anchor.parameters()),
            'lr_regressor_parameters':sum(p.numel()*p.element_size() for p in family.lr.regressor.parameters()),
            'innovation_fitted_buffers':sum(v.numel()*v.element_size() for v in family.detector.state()['buffers'].values()),
            'confidence_control_buffers':sum(v.numel()*v.element_size() for v in family.controls.buffers())},
        'scope':'scoring only, excluding input transfer; LR score includes its necessary feature forward; classifiers/models are kept loaded;10 warmup40 repeats; requires idle GPU'}
    if deployed is not None:
        output['bytes']['deployed_fitted_buffers']=sum(v.numel()*v.element_size() for v in deployed.state()['buffers'].values())
    save_json(directory/'costs.json',output);save_json(source/'costs.json',output)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml');directory=create_run(config,'stream-candidate-cost')
    (directory/'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
