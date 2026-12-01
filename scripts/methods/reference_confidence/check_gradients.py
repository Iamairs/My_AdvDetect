"""冻结工程组合的真实网络CPU float64差分；分别覆盖两个max分量。"""
from pathlib import Path
import argparse
import json
import sys
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.detectors.proposed.reference_confidence import ReferenceConfidenceDetector
from advdetect.models import load_classifier
from advdetect.models.robust_reference import load_reference
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file


def run(source,directory,config):
    torch.set_num_threads(2)
    frozen=json.loads((source/'frozen_setup.json').read_text(encoding='utf-8'))
    ordinary=resolve_path(frozen['ordinary_source']);probe=resolve_path(frozen['source_probe'])
    if sha256_file(ordinary/'innovation_state.pt')!=frozen['state_sha256'] or sha256_file(probe/'control_state.json')!=frozen['control_state_sha256']:
        raise ValueError('Frozen fit state changed')
    if sha256_file(resolve_path(config['model']['checkpoint']))!=frozen['binding']['classifier_sha256']:
        raise ValueError('Frozen classifier changed')
    main,_=load_classifier(config,torch.device('cpu'));reference=load_reference(config)
    method=ReferenceConfidenceDetector(main,reference)
    fitted=torch.load(ordinary/'innovation_state.pt',weights_only=True,map_location='cpu')['state']['buffers']
    controls=json.loads((probe/'control_state.json').read_text(encoding='utf-8'));state=method.state()
    for name in ('feature_mean','feature_std','coefficient','logit_mean'):state['buffers'][name]=fitted[name]
    state['buffers']['component_mean']=torch.tensor(controls['mean']);state['buffers']['component_std']=torch.tensor(controls['std'])
    method.restore(state);method=method.double()
    inputs=torch.load(source/'inputs.pt',weights_only=True,map_location='cpu');images=inputs['originals'].double()
    components=[]
    with torch.no_grad():
        for begin in range(0,len(images),16):
            detail=method.details(images[begin:begin+16]);components.append((detail['components']-method.component_mean)/method.component_std)
    components=torch.cat(components);cases=[]
    for index,name in enumerate(('deployed_reference_component','deployed_norm_component')):
        candidates=((components[:,index]-components[:,1-index])>.05).nonzero().flatten()
        if not len(candidates):raise ValueError('No well-separated real input for component: '+name)
        cases.append((name,int(candidates[0]),None,index))
    target=(method.model(images[:1]).argmax(1)+1)%method.classes
    cases.append(('fixed_wrong_target',0,target,None));result={}
    for name,row,classes,expected_component in cases:
        x=images[row:row+1].clone().requires_grad_();score=method.score(x,classes)
        gradient=torch.autograd.grad(score.sum(),x)[0]
        if not torch.isfinite(gradient).all() or not gradient.abs().max()>0:raise ValueError('Invalid real input gradient: '+name)
        with torch.no_grad():
            details=method.details(x,classes);z=(details['components']-method.component_mean)/method.component_std
        active=int(z.argmax(1))
        if expected_component is not None and active!=expected_component:raise ValueError('Requested component is inactive')
        directions=[]
        for seed in (20261044,20261045):
            direction=torch.randn(x.shape,dtype=x.dtype,generator=torch.Generator().manual_seed(seed));direction/=direction.norm()
            analytic=float((gradient*direction).sum());checks=[]
            for h in (1e-5,1e-6,1e-7):
                with torch.no_grad():numeric=float((method.score(x.detach()+h*direction,classes)-method.score(x.detach()-h*direction,classes))/(2*h))
                error=abs(numeric-analytic)/max(abs(numeric),abs(analytic),1e-10)
                checks.append({'h':h,'analytic':analytic,'numeric':numeric,'relative_error':error})
            if min(v['relative_error'] for v in checks)>1e-3:raise ValueError('Real gradient finite difference failed: '+name)
            directions.append({'seed':seed,'checks':checks})
        result[name]={'original_id':int(inputs['ids'][row]),'active_component':active,'standardized_components':z.tolist(),
            'gradient_l2':float(gradient.norm()),'directions':directions}
    report={'source':str(source),'checks':result,'detector_code_sha256':sha256_file(ROOT/'src/advdetect/detectors/proposed/reference_confidence.py'),
        'prototype_state_sha256':frozen['state_sha256'],'control_state_sha256':frozen['control_state_sha256'],
        'scope':'Actual frozen two-network formula cast to CPU float64; default argmax cases cover both max branches, plus fixed wrong target. Numerical P0, not robustness evidence.'}
    save_json(directory/'gradient_check.json',report)
    print(json.dumps({name:[min(v['relative_error'] for v in d['checks']) for d in value['directions']] for name,value in result.items()}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-run',required=True)
    args=parser.parse_args();source=resolve_path(args.source_run);config=load_config(source/'config.yaml')
    config['output_root']='outputs/reference_confidence';config['device']='cpu'
    directory=create_run(config,'reference-confidence-gradcheck');(directory/'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
