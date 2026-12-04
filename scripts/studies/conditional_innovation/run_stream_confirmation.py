"""冻结工程候选的流式强攻击；开发16图与独立确认64图明确分阶段。"""
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from advdetect.attacks.standard.library import build_attack
from advdetect.attacks.adaptive import stream_joint_pgd,stream_joint_apgd,stream_joint_square
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r010_conditional_innovation import ConditionalLogitInnovation
from research.r010_conditional_innovation.controls import ConfidenceControls
from research.r005_layer_contribution.pool import CandidatePool
from scripts.common.fetch_robust_anchor import load_anchor
from scripts.studies.conditional_innovation.probe_innovation import Family
from scripts.studies.layer_contribution.run_layer_contribution import paired_bootstrap


def atomic_torch(value,path):
    temporary=path.with_suffix('.pending.pt');torch.save(value,temporary);os.replace(temporary,path)


def setup(config,directory):
    cfg=config['stream_confirmation'];probe=resolve_path(cfg['source_probe_run'])
    origin=json.loads((probe/'source_state.json').read_text(encoding='utf-8'));ordinary=resolve_path(origin['ordinary_source'])
    saved=torch.load(ordinary/'innovation_state.pt',map_location='cpu',weights_only=True)
    if sha256_file(ordinary/'innovation_state.pt')!=origin['state_sha256']:raise ValueError('Frozen innovation state changed')
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Frozen method changed: '+name)
    exp=Experiment(config,directory)
    if exp.binding!=saved['binding']:raise ValueError('Model/data identity differs')
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Reference weight changed')
    params=config['conditional_innovation']
    method=ConditionalLogitInnovation(exp.model,load_anchor(config).to(exp.device),10,512,params['feature_module'],params['ridge'],params['covariance_shrinkage']).to(exp.device)
    method.restore(saved['state']);controls=ConfidenceControls().to(exp.device)
    control=json.loads((probe/'control_state.json').read_text(encoding='utf-8'))
    if sha256_file(ROOT/'research/r010_conditional_innovation/controls.py')!=control['source_sha256']:raise ValueError('Control code changed')
    controls.mean.copy_(torch.tensor(control['mean'],device=exp.device));controls.std.copy_(torch.tensor(control['std'],device=exp.device))
    lr=load_verified_legacy_lr(exp,config,resolve_path(config['robust_anchor_study']['source_saliency_run']))
    family=Family(exp.model,method,lr,controls);family.names=list(cfg['modes'])
    frozen={'ordinary_source':str(ordinary),'state_sha256':origin['state_sha256'],'source_probe':str(probe),
        'control_state_sha256':sha256_file(probe/'control_state.json'),'binding':exp.binding,'primary':cfg['primary_mode'],
        'streaming_code_sha256':sha256_file(ROOT/'src/advdetect/attacks/adaptive/streaming.py'),
        'family_sha256':sha256_file(ROOT/'scripts/studies/conditional_innovation/probe_innovation.py'),'scope':cfg['scope'],
        'entrypoint_sha256':sha256_file(Path(__file__))}
    if (directory/'frozen_setup.json').is_file():
        if json.loads((directory/'frozen_setup.json').read_text(encoding='utf-8'))!=frozen:raise ValueError('Frozen protocol changed; cannot silently resume')
    else:
        save_json(directory/'frozen_setup.json',frozen);(directory/'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    return exp,family


@torch.no_grad()
def collect(family,images,batch):
    logits=[];scores={n:[] for n in family.names}
    for begin in range(0,len(images),batch):
        output,values,_=family.evaluate(images[begin:begin+batch].to(family.device))
        logits.append(output.cpu())
        for name,value in values.items():scores[name].append(value.cpu().numpy())
    return {'logits':torch.cat(logits),'scores':{n:np.concatenate(v) for n,v in scores.items()}}


def prepare(exp,family,config,directory):
    cfg=config['stream_confirmation'];probe=resolve_path(cfg['source_probe_run'])
    if cfg['phase']=='development16':
        reference=resolve_path(cfg['reference_probe_run'])
        if json.loads((reference/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Reference probe incomplete')
        previous=torch.load(reference/'common_pool.pt',map_location='cpu',weights_only=True)
        ids=previous['ids'];original=previous['originals'];labels=previous['labels']
        inputs=torch.load(resolve_path(config['robust_anchor_study']['source_saliency_run'])/'evaluation_inputs.pt',map_location='cpu',weights_only=True)
        if inputs['test']['ids'].tolist()!=list(range(1000)):raise ValueError('Expected fixed development IDs')
        warm=inputs['adversarial']['images'][ids.numpy()]
        thresholds=json.loads((probe/'calibration.json').read_text(encoding='utf-8'))
        thresholds={n:thresholds[n] for n in family.names}
        initial=[(original,np.arange(len(ids))),(warm,np.arange(len(ids)))]
        save_json(directory/'study_splits.json',{'scope':'already used16 development images','ids':ids.tolist(),'fresh_confirmation':False})
        data={'ids':ids,'originals':original,'labels':labels,'warm':warm,'thresholds':thresholds}
    else:
        development=cfg.get('development_run')
        if not development:raise ValueError('Completed development_run required before independent data access')
        development=resolve_path(development)
        if json.loads((development/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Development not complete')
        old_cfg=load_config(development/'config.yaml')['stream_confirmation']
        if (old_cfg['primary_mode'],old_cfg['modes'],old_cfg['source_probe_run'])!=(cfg['primary_mode'],cfg['modes'],cfg['source_probe_run']):raise ValueError('Candidate changed after development freeze')
        metrics=json.loads((development/'adaptive_metrics.json').read_text(encoding='utf-8'))
        if metrics['methods'][cfg['primary_mode']]['success']==metrics['n']:raise ValueError('Candidate fully broken in development; do not expand')
        cal_ids=list(range(*cfg['normal_calibration_range']));eval_ids=list(range(*cfg['normal_evaluation_range']))
        if set(cal_ids)&set(eval_ids) or min(cal_ids+eval_ids)<2000:raise ValueError('Independent identity ranges overlap development/calibration')
        def pixels(indices):
            return torch.stack([exp.data['test'].source[int(i)][0] for i in indices]),torch.tensor([exp.data['test'].source[int(i)][1] for i in indices])
        calibration,cal_labels=pixels(cal_ids);normal,normal_labels=pixels(eval_ids)
        cal=collect(family,calibration,cfg['scoring_batch_size']);clean=collect(family,normal,cfg['scoring_batch_size'])
        thresholds={n:calibrate_threshold(v,config['evaluation']['target_fpr']) for n,v in cal['scores'].items()}
        correct=clean['logits'].argmax(1).eq(normal_labels).nonzero().flatten().numpy()
        rng=np.random.default_rng(cfg['seed']);selected=np.sort(rng.choice(correct,int(cfg['joint_samples']),replace=False))
        torch.manual_seed(cfg['seed']);attack=build_attack(exp.model,config['attack']);adversarial=[]
        for begin in range(0,len(normal),config['batch_size']):
            x=normal[begin:begin+config['batch_size']].to(exp.device);y=normal_labels[begin:begin+len(x)].to(exp.device)
            adversarial.append(attack(x,y).cpu())
        adversarial=torch.cat(adversarial)
        if (adversarial-normal).abs().max()>cfg['pgd']['epsilon']+1e-6:raise AssertionError('Ordinary PGD budget violated')
        adv=collect(family,adversarial,cfg['scoring_batch_size']);cp=clean['logits'].argmax(1).numpy();ap=adv['logits'].argmax(1).numpy();y=normal_labels.numpy()
        ordinary={n:detection_metrics(clean['scores'][n],adv['scores'][n],cp,ap,y,thresholds[n]) for n in family.names}
        save_json(directory/'ordinary_metrics.json',ordinary)
        atomic_torch({'calibration_ids':cal_ids,'calibration_images':calibration,'calibration_labels':cal_labels,'calibration':cal,
            'evaluation_ids':eval_ids,'images':normal,'labels':normal_labels,'clean':clean,'adversarial_images':adversarial,'adversarial':adv},directory/'normal_data.pt')
        ids=torch.tensor(np.asarray(eval_ids)[selected]);original=normal[selected];labels=normal_labels[selected];warm=adversarial[selected]
        initial=[(original,np.arange(len(ids))),(warm,np.arange(len(ids)))]
        if cfg.get('ordinary_autoattack'):
            aa_cfg={**config['attack'],'name':'autoattack','version':'standard','n_classes':10,'seed':cfg['seed'],'verbose':False}
            aa=build_attack(exp.model,aa_cfg);pieces=[]
            for begin in range(0,len(original),cfg['batch_size']):pieces.append(aa(original[begin:begin+cfg['batch_size']].to(exp.device),labels[begin:begin+cfg['batch_size']].to(exp.device)).cpu())
            aa_images=torch.cat(pieces);aa_scores=collect(family,aa_images,cfg['scoring_batch_size']);clean64=collect(family,original,cfg['scoring_batch_size'])
            save_json(directory/'ordinary_autoattack_metrics.json',{n:detection_metrics(clean64['scores'][n],aa_scores['scores'][n],clean64['logits'].argmax(1).numpy(),aa_scores['logits'].argmax(1).numpy(),labels.numpy(),thresholds[n]) for n in family.names})
            atomic_torch({'images':aa_images,'ids':ids,'config':aa_cfg},directory/'ordinary_autoattack.pt');initial.append((aa_images,np.arange(len(ids))))
        data={'ids':ids,'originals':original,'labels':labels,'warm':warm,'thresholds':thresholds}
        save_json(directory/'study_splits.json',{'scope':'new independent confirmation of a frozen engineering candidate','normal_calibration_ids':cal_ids,'normal_evaluation_ids':eval_ids,
            'joint_ids':ids.tolist(),'selection':'fixed seed uniform64 among primary-correct normal evaluation images','remaining_reserved_test_ids':list(range(max(eval_ids)+1,10000)),
            'development_source':str(development),'fresh_confirmation':True})
    atomic_torch(data,directory/'inputs.pt');save_json(directory/'calibration.json',data['thresholds'])
    return data,initial


def run(config,directory):
    cfg=config['stream_confirmation'];exp,family=setup(config,directory)
    if (directory/'inputs.pt').is_file():
        data=torch.load(directory/'inputs.pt',map_location='cpu',weights_only=True);initial=[]
        if not (directory/'common_pool.pt').is_file():
            initial=[(data['originals'],np.arange(len(data['ids']))),(data['warm'],np.arange(len(data['ids'])))]
            if (directory/'ordinary_autoattack.pt').is_file():initial.append((torch.load(directory/'ordinary_autoattack.pt',map_location='cpu',weights_only=True)['images'],np.arange(len(data['ids']))))
    else:data,initial=prepare(exp,family,config,directory)
    ids=data['ids'];original=data['originals'];labels=data['labels'];thresholds=data['thresholds'];epsilon=cfg['pgd']['epsilon']
    if any(float(cfg[p]['epsilon'])!=float(epsilon) for p in ['apgd','square']) or float(config['attack']['epsilon'])!=float(epsilon):raise ValueError('Attack budgets differ')
    true=torch.stack([exp.data['test'].source[int(i)][0] for i in ids]);torch.testing.assert_close(true,original)
    with torch.no_grad():
        if not exp.model(original.to(exp.device)).argmax(1).cpu().eq(labels).all():raise ValueError('Joint cohort must be originally correct')
    pool=CandidatePool(original,labels,family.names,thresholds,epsilon);captures={};done={phase:{n:[] for n in family.names} for phase in ['pgd','apgd','square']};events=[]
    if (directory/'common_pool.pt').is_file():
        prior=torch.load(directory/'common_pool.pt',map_location='cpu',weights_only=False)
        if prior['names']!=family.names:raise ValueError('Resumed variant order differs')
        pool.success[:]=prior['success'].numpy();pool.witness.copy_(prior['witnesses']);pool.witness_score[:]=prior['witness_scores']
        captures=prior['captures'];done=prior['completed_rows'];events=prior['events']
    @torch.no_grad()
    def observe(images,rows):
        rows=np.asarray(rows,dtype=np.int64);images=images.detach();needed=[n for j,n in enumerate(family.names) if not pool.success[rows,j].all()]
        before=pool.success[rows].copy();values={n:np.full(len(rows),thresholds[n]['threshold']+thresholds[n]['score_scale']+1.) for n in family.names}
        if needed:
            logits,scores,_=family.evaluate(images.to(exp.device),needed);pred=logits.argmax(1).cpu().numpy()
            values.update({n:v.detach().cpu().numpy() for n,v in scores.items()})
        else:pred=labels[rows].numpy()
        # Preserve the captured witness for already-solved method/image pairs.
        for j,n in enumerate(family.names):values[n][before[:,j]]=thresholds[n]['threshold']+thresholds[n]['score_scale']+1.
        cpu=images.cpu();pool.consume(cpu,rows,pred,values);new=pool.success[rows]&~before
        if new.any():
            context=cpu.clone();context_rows=torch.tensor(rows)
            for row,j in {(int(rows[local]),int(j)) for local,j in np.argwhere(new)}:
                n=family.names[j];possible=np.flatnonzero((rows==row)&(pred!=labels[rows].numpy())&(values[n]<=thresholds[n]['threshold']))
                local=int(possible[np.argmin(values[n][possible])])
                torch.testing.assert_close(cpu[local],pool.witness[row,j],rtol=0,atol=0)
                captures[f'{row}/{n}']={'images':context,'rows':context_rows,'position':local}
    def solved(rows,name):return pool.success[np.asarray(rows,dtype=int),family.names.index(name)]
    def persist(phase,method=None):
        atomic_torch({'ids':ids,'labels':labels,'originals':original,'names':family.names,'success':torch.tensor(pool.success),'witnesses':pool.witness,
            'witness_scores':pool.witness_score,'captures':captures,'completed_rows':done,'events':events},directory/'common_pool.pt')
        save_json(directory/'progress.json',{'pid':os.getpid(),'phase':phase,'method':method,'n':len(ids),'success_counts':{n:int(pool.success[:,j].sum()) for j,n in enumerate(family.names)}})
    for x,rows in initial:
        for begin in range(0,len(x),cfg['scoring_batch_size']):observe(x[begin:begin+cfg['scoring_batch_size']],rows[begin:begin+cfg['scoring_batch_size']])
    if not (directory/'sources_scored.json').is_file() and cfg['phase']=='development16':
        sources=[resolve_path(cfg['source_probe_run']),resolve_path(cfg['reference_probe_run']),resolve_path(config['robust_support_study']['source_guard_run']),
                 resolve_path(config['robust_support_study']['source_anchor_run'])]
        current=resolve_path(json.loads((sources[0]/'source_state.json').read_text(encoding='utf-8'))['reference_apgd'])
        visited=set()
        while current not in visited:
            visited.add(current);sources.append(current)
            if not (current/'source_state.json').is_file():break
            lineage=json.loads((current/'source_state.json').read_text(encoding='utf-8'));parent=lineage.get('pgd_source') or lineage.get('previous_attack_source')
            if not parent:break
            current=resolve_path(parent)
        sources.append(resolve_path(config['robust_anchor_study']['source_saliency_run']))
        for source in dict.fromkeys(sources):
            previous=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True);torch.testing.assert_close(previous['ids'],ids)
            torch.testing.assert_close(previous['originals'],original);torch.testing.assert_close(previous['labels'],labels)
            for j in range(len(previous['names'])):observe(previous['witnesses'][:,j],np.arange(len(ids)))
            if cfg['include_previous_trajectories']:
                pattern='joint_candidates_*.pt' if source==sources[-1] else 'candidates_*.pt'
                for path in sorted(source.glob(pattern)):
                    archived=torch.load(path,map_location='cpu',weights_only=False)
                    for begin in range(0,len(archived['images']),cfg['scoring_batch_size']):observe(archived['images'][begin:begin+cfg['scoring_batch_size']],archived['indices'][begin:begin+cfg['scoring_batch_size']])
            persist('scoring_previous_sources');print('Scored source',source.name,flush=True)
        save_json(directory/'sources_scored.json',{'sources':[str(p) for p in dict.fromkeys(sources)]})
    persist('sources_ready')
    order=[cfg['primary_mode'],*[n for n in family.names if n!=cfg['primary_mode']]]
    for phase in ['pgd','apgd','square']:
        for name in order:
            while True:
                remaining=[i for i in pool.unresolved(name,np.ones(len(ids),dtype=bool)) if int(i) not in done[phase][name]]
                if not remaining:break
                rows=np.asarray(remaining[:1 if phase=='square' else cfg['batch_size']],dtype=np.int64)
                persist(phase,name);x=original[rows].to(exp.device);y=labels[rows].to(exp.device)
                print('Stream attack',phase,name,rows.tolist(),flush=True)
                if phase=='pgd':result=stream_joint_pgd(family,family.detector.anchor,name,x,y,rows,data['warm'][rows].to(exp.device),thresholds[name],cfg['pgd'],observe,solved)
                elif phase=='apgd':result=stream_joint_apgd(family,family.detector.anchor,name,x,y,rows,thresholds[name],cfg['apgd'],observe,solved)
                else:result=stream_joint_square(family,name,x,int(y[0]),int(rows[0]),thresholds[name],cfg['square'],observe,solved)
                events.append({'phase':phase,'method':name,'rows':rows.tolist(),**result});done[phase][name].extend(rows.tolist());persist('batch_complete',name)
    verified={}
    with torch.no_grad():
        for j,name in enumerate(family.names):
            valid=0
            for row in np.flatnonzero(pool.success[:,j]):
                capture=captures[f'{row}/{name}'];x=capture['images'].to(exp.device);position=capture['position'];context_rows=capture['rows']
                logits,values,_=family.evaluate(x,[name]);pixel=(x.cpu()-original[context_rows]).flatten(1).abs().amax(1)
                good=logits.argmax(1).cpu().ne(labels[context_rows])&values[name].cpu().le(thresholds[name]['threshold'])&pixel.le(epsilon+1e-6)
                good&=torch.isfinite(x.cpu().flatten(1)).all(1)&x.cpu().flatten(1).amin(1).ge(0)&x.cpu().flatten(1).amax(1).le(1)
                if not good[position]:raise AssertionError('Captured deployment witness failed: '+name)
                torch.testing.assert_close(x[position].cpu(),pool.witness[row,j]);valid+=1
            verified[name]={'success':int(pool.success[:,j].sum()),'verified':valid,'n':len(ids)}
    save_json(directory/'adaptive_metrics.json',{'n':len(ids),'phase':cfg['phase'],'methods':verified,
        'scope':'common candidate union; skip scoring already-broken method/image pairs; exact capture batch contexts retained for independent replay; no full image trajectories saved'})
    save_json(directory/'paired_comparisons.json',{n:paired_bootstrap(pool.success[:,family.names.index(n)],pool.success[:,family.names.index(cfg['primary_mode'])],
        config['saliency_study']['bootstrap_repetitions'],cfg['seed']) for n in family.names if n!=cfg['primary_mode']});persist('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/experiments/studies/conditional_innovation/cifar10_stream_development.yaml');parser.add_argument('--resume')
    args=parser.parse_args()
    if args.resume:
        import psutil
        directory=resolve_path(args.resume);worker=json.loads((directory/'worker.json').read_text(encoding='utf-8'))
        if psutil.pid_exists(worker['pid']) and 'run_stream_confirmation.py' in ' '.join(psutil.Process(worker['pid']).cmdline()):raise ValueError('Matching worker is still alive; do not resume')
        config=load_config(directory/'config.yaml')
        metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'));history=metadata.get('previous_failures',[])
        if metadata['status']!='complete':history.append({'status':metadata['status'],'error':metadata.get('error')})
        finish_run(directory,'running',previous_failures=history,error=None)
    else:config=load_config(args.config);directory=create_run(config,'stream-confirmation')
    save_json(directory/'worker.json',{'pid':os.getpid()});print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
