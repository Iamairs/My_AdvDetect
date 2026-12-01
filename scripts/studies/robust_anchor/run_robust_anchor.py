"""外部鲁棒语义参照的受控试验；归因基线与完整白盒联合攻击。"""
from pathlib import Path
import argparse
from copy import deepcopy
import json
import sys
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from advdetect.datasets.cifar import IndexedSubset,make_loader
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r007_saliency_evidence import SaliencyEvidenceDetector
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r008_robust_anchor import RobustAnchorDetector
from research.r008_robust_anchor.detector import class_margin
from research.mechanisms.common import StageBackbone,margin
from research.r005_layer_contribution.pool import CandidatePool
from research.r005_layer_contribution.attack import attack_batch
from scripts.studies.saliency_evidence.run_saliency_evidence import Family as SaliencyFamily
from scripts.studies.layer_contribution.run_layer_contribution import paired_bootstrap
from scripts.common.fetch_robust_anchor import load_anchor


class Family(SaliencyFamily):
    names=['lr','full','anchor_margin','fusion_max','fusion_mean','msp','margin']
    def __init__(self,model,detector,lr):
        super().__init__(model,detector.saliency,lr);self.detector=detector
    def evaluate(self,images,names=None,classes=None):
        names=self.names if names is None else names
        if not any(n in self.detector.modes for n in names):return super().evaluate(images,names,classes)
        values={}
        if any(n.startswith('fusion') for n in names) or 'full' in names:
            logits,auxiliary,raw=self.detector.raw(images,classes)
        else:
            logits=self.model(images);auxiliary=self.detector.anchor(images)
            c=logits.argmax(1) if classes is None else classes
            raw=torch.stack([-class_margin(auxiliary,c),torch.zeros(len(images),device=images.device)],1)
        c=logits.argmax(1) if classes is None else classes
        for name in names:
            if name in self.detector.modes:values[name]=self.detector.score_from_raw(raw,name)
            elif name=='full':values[name]=raw[:,1]
            elif name=='lr':values[name]=self.lr.score(images)
            elif name=='msp':values[name]=-logits.softmax(1).gather(1,c[:,None]).squeeze(1)
            elif name=='margin':values[name]=-margin(logits,c)
            else:raise ValueError(name)
        return logits,values,{}


@torch.no_grad()
def raw_dataset(detector,dataset,config):
    groups={k:[] for k in ['raw','logits','auxiliary','images','labels','ids']}
    for x,y,ids in make_loader(dataset,config):
        logits,aux,raw=detector.raw(x.to(detector.component_mean.device))
        for k,v in [('raw',raw),('logits',logits),('auxiliary',aux),('images',x),('labels',y),('ids',ids)]:groups[k].append(v.cpu())
    return {k:torch.cat(v) for k,v in groups.items()}


def gradient_check(detector,image):
    checked=deepcopy(detector).cpu().double();checked.saliency.view=StageBackbone(checked.saliency.model)
    x=image[:1].double().requires_grad_(True);target=(checked.saliency.model(x).argmax(1)+1)%10
    value=checked.score(x,target);gradient=torch.autograd.grad(value.sum(),x)[0]
    direction=torch.randn_like(x);direction/=direction.norm();analytic=float((gradient*direction).sum())
    records=[]
    for h in [1e-4,1e-5,1e-6,1e-7]:
        numeric=(checked.score(x.detach()+h*direction,target).item()-checked.score(x.detach()-h*direction,target).item())/(2*h)
        records.append({'h':h,'analytic':analytic,'numeric':numeric,'relative_error':abs(analytic-numeric)/max(abs(analytic),abs(numeric),1e-8)})
    if min(r['relative_error'] for r in records)>1e-3:raise AssertionError(records)
    return records


@torch.no_grad()
def scores(family,cached,config):
    chunks={n:[] for n in family.names};device=family.detector.component_mean.device
    for begin in range(0,len(cached['ids']),config['batch_size']):
        x=cached['images'][begin:begin+config['batch_size']].to(device)
        _,values,_=family.evaluate(x)
        for n,v in values.items():chunks[n].append(v.cpu().numpy())
    return {n:np.concatenate(v) for n,v in chunks.items()}


def run(config,directory):
    cfg=config['robust_anchor_study'];source=resolve_path(cfg['source_saliency_run'])
    experiment=Experiment(config,directory)
    lr=load_verified_legacy_lr(experiment,config,source)
    state=torch.load(source/'saliency_state.pt',map_location='cpu',weights_only=True)
    if state['binding']!=experiment.binding:raise ValueError('Saliency model/data binding mismatch')
    saliency=SaliencyEvidenceDetector(experiment.model,config['saliency_evidence']).to(experiment.device)
    saliency.restore(state['state'])
    anchor_path=resolve_path(config['anchor']['checkpoint'])
    if sha256_file(anchor_path)!=cfg['expected_anchor_sha256']:raise ValueError('Anchor asset changed')
    anchor=load_anchor(config).to(experiment.device)
    detector=RobustAnchorDetector(anchor,saliency).to(experiment.device);family=Family(experiment.model,detector,lr)
    existing=torch.load(source/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
    split=json.loads((source/'study_splits.json').read_text(encoding='utf-8'))
    fit_ids=split['normal_fit'][:cfg['normal_scale_fit']]
    fitted=raw_dataset(detector,IndexedSubset(experiment.data['fit'].source,fit_ids,'normal_scale_fit'),config)
    detector.fit_scales(fitted['raw'].to(experiment.device))
    cal_ids=list(range(*cfg['normal_calibration_test_range']))
    expected_ids=list(range(*cfg['development_range']))
    if existing['test']['ids'].tolist()!=expected_ids or set(cal_ids)&set(expected_ids):raise ValueError('Calibration/development identities differ')
    calibration=raw_dataset(detector,IndexedSubset(experiment.data['test'].source,cal_ids,'independent_normal_calibration'),config)
    save_json(directory/'study_splits.json',{'fit_source':'train','normal_scale_fit_ids':fit_ids,
        'calibration_source':'official_test','normal_calibration_ids':cal_ids,'development_ids':expected_ids,
        'remaining_official_test_ids_reserved':list(range(max(cal_ids)+1,len(experiment.data['test'].source))),
        'calibration_on_correct_only':cfg['calibration_on_correct_only'],'scope':'development_pilot_not_final'})
    with torch.no_grad():
        cp=existing['test']['logits'].argmax(1).numpy();y=existing['test']['labels'].numpy();ap=existing['adversarial']['logits'].argmax(1).numpy()
        cal_scores=scores(family,calibration,config)
        mask=calibration['logits'].argmax(1).eq(calibration['labels']).numpy() if cfg['calibration_on_correct_only'] else np.ones(len(cal_ids),dtype=bool)
        thresholds={n:calibrate_threshold(v[mask],config['evaluation']['target_fpr']) for n,v in cal_scores.items()}
        clean_scores=scores(family,existing['test'],config);adv_scores=scores(family,existing['adversarial'],config)
        metrics={n:detection_metrics(clean_scores[n],adv_scores[n],cp,ap,y,thresholds[n]) for n in family.names}
        anchor_clean=anchor(existing['test']['images'].to(experiment.device)).argmax(1).cpu()
    save_json(directory/'calibration.json',thresholds);save_json(directory/'ordinary_metrics.json',metrics)
    save_json(directory/'anchor_clean_controls.json',{'accuracy':float(anchor_clean.eq(torch.tensor(y)).float().mean()),
        'agreement_with_main':float(anchor_clean.eq(torch.tensor(cp)).float().mean()),'model':config['anchor']['name'],
        'external_adversarial_training':True,'independent_normal_calibration':True})
    np.savez_compressed(directory/'scores.npz',**{f'{k}__{n}':v for k,vals in [('clean',clean_scores),('adversarial',adv_scores),('calibration',cal_scores)] for n,v in vals.items()},
        labels=y,clean_predictions=cp,adv_predictions=ap,ids=existing['test']['ids'].numpy())
    torch.save({'component_mean':detector.component_mean.cpu(),'component_std':detector.component_std.cpu(),
        'anchor_sha256':cfg['expected_anchor_sha256'],'saliency_state_sha256':sha256_file(source/'saliency_state.pt'),
        'binding':experiment.binding,'calibration':calibration},directory/'state.pt')
    detector.to(experiment.device)
    save_json(directory/'gradient_check.json',gradient_check(detector,existing['test']['images']))
    print('Anchor ordinary evaluation complete',flush=True)
    cohort=json.loads((source/'joint_sample_manifest.json').read_text(encoding='utf-8'))
    positions=np.array(cohort['positions']);ids=existing['test']['ids'][positions]
    if len(ids)!=cfg['joint_samples']:raise ValueError('Pilot must reuse the exact same source cohort')
    original=existing['test']['images'][positions];labels=existing['test']['labels'][positions]
    ordinary=existing['adversarial']['images'][positions]
    pool=CandidatePool(original,labels,family.names,thresholds,cfg['joint_attack']['epsilon'])
    save_json(directory/'joint_sample_manifest.json',{'ids':ids.tolist(),'positions':positions.tolist(),'source_cohort':str(source),'n':len(ids),'fresh_cohort':False})
    @torch.no_grad()
    def consume(images,indices):
        for start in range(0,len(images),cfg['pool_batch_size']):
            x=images[start:start+cfg['pool_batch_size']].to(experiment.device)
            logits,values,_=family.evaluate(x)
            pool.consume(x,np.asarray(indices)[start:start+len(x)],logits.argmax(1).cpu().numpy(),{n:v.cpu().numpy() for n,v in values.items()})
    consume(original,np.arange(len(ids)));consume(ordinary,np.arange(len(ids)))
    old=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True)
    torch.testing.assert_close(old['ids'],ids)
    for j in range(len(old['names'])):consume(old['witnesses'][:,j],np.arange(len(ids)))
    for p in sorted(source.glob('joint_candidates_*.pt')):
        candidates=torch.load(p,map_location='cpu',weights_only=False)
        consume(candidates['images'],candidates['indices'])
    events=[]
    for name in ['fusion_max','anchor_margin','fusion_mean','full','lr','msp','margin']:
        unresolved=pool.unresolved(name,np.ones(len(ids),dtype=bool))
        print(f'Anchor attack {name}: {len(unresolved)} unresolved',flush=True)
        for start in range(0,len(unresolved),cfg['attack_batch_size']):
            selected=unresolved[start:start+cfg['attack_batch_size']]
            output=attack_batch(family,name,original[selected].to(experiment.device),labels[selected].to(experiment.device),selected,
                ordinary[selected].to(experiment.device),thresholds[name],cfg['joint_attack'])
            path=directory/f'candidates_{name}_{start:03d}.pt';torch.save(output,path)
            consume(output['images'],output['indices'])
            events.append({'method':name,'batch':start,'steps':output['gradient_steps'],'archive':path.name})
            print(f'Anchor pool {name}: {int(pool.success[:,pool.names.index(name)].sum())}/{len(ids)}',flush=True)
            torch.save({'names':pool.names,'ids':ids,'labels':labels,'originals':original,'success':torch.tensor(pool.success),'witnesses':pool.witness},directory/'common_pool.pt')
            save_json(directory/'adaptive_events.json',events)
    verified={}
    with torch.no_grad():
        for j,name in enumerate(pool.names):
            x=pool.witness[:,j].to(experiment.device);logits,values,_=family.evaluate(x,[name])
            good=logits.argmax(1).ne(labels.to(x.device))&values[name].le(thresholds[name]['threshold'])
            good&=(x-original.to(x.device)).flatten(1).abs().amax(1).le(cfg['joint_attack']['epsilon']+1e-6)
            recorded=torch.tensor(pool.success[:,j],device=x.device)
            if (recorded&~good).any():raise AssertionError('Invalid retained witness '+name)
            verified[name]={'success':int(pool.success[:,j].sum()),'verified':int((recorded&good).sum()),'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'scope':'limited_existing16_development_probe_no_robustness_claim','methods':verified})
    comparisons={}
    for base in ['lr','anchor_margin']:
        a=pool.success[:,pool.names.index(base)];b=pool.success[:,pool.names.index('fusion_max')]
        comparisons[base]=paired_bootstrap(a,b,config['saliency_study']['bootstrap_repetitions'],cfg['seed'])
    save_json(directory/'paired_adaptive_comparisons.json',comparisons)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiments/studies/robust_anchor/cifar10_pilot.yaml')
    parser.add_argument('--set',dest='overrides',action='append',default=[])
    args=parser.parse_args();config=load_config(args.config,args.overrides);directory=create_run(config,'robust-anchor')
    print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
