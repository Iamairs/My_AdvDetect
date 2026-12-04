"""Strengthen QF evaluation using raw-equivalent constraints, never edit canonical data."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch
from advdetect.utils.artifacts import choose_device,save_json,sha256_file,seed_everything,stable_hash
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import load_data,stack_data,paired_metrics
from research.r015_sar_benchmark.experiment import atomic_save,collect,refine_low_scores
from research.r013_lr_resnet18_sweep.core import update_candidates
from advdetect.attacks.adaptive.streaming import stream_joint_pgd
from research.r015_sar_benchmark.raw_attack import RawAcceptanceProxy
from scripts.studies.sar_benchmark.resume_robust import prime_budget


def run(directory,verify=False):
    cfg=load_config(directory/'config.yaml')
    audit_cfg=load_config('configs/experiments/studies/sar_benchmark/fusion_raw_attack.yaml')
    device=choose_device(cfg['device']);torch.set_num_threads(cfg['cpu_threads'])
    frozen_hash=sha256_file(directory/'frozen_detectors.pt')
    source_binding={'frozen_detector_sha256':frozen_hash,'config_sha256':stable_hash(cfg),'audit_config':audit_cfg,
                    'thresholds_sha256':sha256_file(directory/'thresholds.json'),
                    'normal_scores_sha256':sha256_file(directory/'normal_scores.pt'),
                    'script_sha256':sha256_file(Path(__file__)),
                    'proxy_source_sha256':sha256_file(ROOT/'research/r015_sar_benchmark/raw_attack.py'),
                    'streaming_attack_source_sha256':sha256_file(ROOT/'src/advdetect/attacks/adaptive/streaming.py')}
    source_path=directory/'raw_constraint_source.json'
    if source_path.is_file() and json.loads(source_path.read_text(encoding='utf-8'))!=source_binding:
        raise ValueError('Raw audit implementation/config changed')
    save_json(source_path,source_binding)
    frozen=torch.load(directory/'frozen_detectors.pt',map_location=device,weights_only=False)
    if frozen['config_sha256']!=stable_hash(cfg):
        raise ValueError('Fusion config no longer matches frozen detectors')
    methods=frozen['methods'];del frozen
    fusion=methods['CSRD_QF'].eval().requires_grad_(False)
    data,_,_=load_data(cfg);all_x,all_y,_=stack_data(data['evaluation'])
    canonical=torch.load(directory/'scores/adaptive_CSRD_QF.pt',map_location='cpu',weights_only=False)
    normal=torch.load(directory/'normal_scores.pt',map_location='cpu',weights_only=False)['scores']['CSRD_QF']['evaluation']
    calibration=json.loads((directory/'thresholds.json').read_text(encoding='utf-8'))['CSRD_QF']['target_calibration']
    positions=canonical['positions'];originals=all_x[positions];labels=all_y[positions]
    prime_budget(methods,originals[:1].to(device),cfg['fusion']['solver_max_iter'])
    path=directory/'scores/adaptive_union_CSRD_QF.pt'
    if verify:
        saved=torch.load(path,map_location='cpu',weights_only=False)
        logits,scores=collect(fusion,saved['images'],device,batch=4)
        torch.testing.assert_close(logits,saved['logits'],atol=2e-4,rtol=2e-4)
        torch.testing.assert_close(scores,saved['scores'],atol=2e-4,rtol=2e-4)
        if not torch.equal(logits.argmax(1),saved['logits'].argmax(1)) or not torch.equal(scores.le(calibration['threshold']),saved['scores'].le(calibration['threshold'])):
            raise AssertionError('Raw-audit union decisions changed')
        if (saved['images']-originals).abs().max()>audit_cfg['epsilon']+1e-6 or saved['images'].min()<0 or saved['images'].max()>1:
            raise AssertionError('Raw-audit union budget violation')
        metrics=paired_metrics(normal['scores'][positions],scores,labels,normal['logits'][positions],logits,calibration['threshold'])
        recorded=json.loads((directory/'adaptive_raw_constraint_union_metrics.json').read_text(encoding='utf-8'))
        if metrics['joint_bypass_clean_correct']!=recorded['joint_bypass_clean_correct']:
            raise AssertionError('Raw-audit union aggregate changed')
        save_json(directory/'raw_constraint_replay_audit.json',{'witnesses_replayed':len(labels),'max_score_error':float((scores-saved['scores']).abs().max()),
                  'all_predicted_classes_and_threshold_decisions_match':True,'joint_bypass_clean_correct':metrics['joint_bypass_clean_correct']})
        print('RAW_UNION_VERIFIED='+str(directory),flush=True);return
    payloads=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((directory/'adaptive/CSRD_QF').glob('*.pt'))]
    images=torch.cat([p['images'] for p in payloads]);ids=torch.cat([p['ids'] for p in payloads])
    if not torch.equal(ids,canonical['ids']):
        raise AssertionError('Canonical witness order mismatch')
    best_images,best_logits,best_scores=images.clone(),canonical['logits'].clone(),canonical['scores'].clone()
    correct=normal['logits'][positions].argmax(1).eq(labels)
    accepted=correct & best_logits.argmax(1).ne(labels) & best_scores.le(calibration['threshold'])
    unresolved=torch.where(correct & ~accepted)[0]
    proxy=RawAcceptanceProxy(fusion,calibration['threshold'],audit_cfg['interior_margin']).to(device).eval().requires_grad_(False)
    binding=stable_hash({'source_binding':source_binding,'canonical_sha256':sha256_file(directory/'scores/adaptive_CSRD_QF.pt')})
    batch=int(audit_cfg['batch_size'])
    for start in range(0,len(unresolved),batch):
        index=unresolved[start:start+batch]
        cache=directory/'adaptive_raw_constraints_QF'/f'{start:05d}.pt'
        if cache.is_file():
            result=torch.load(cache,map_location='cpu',weights_only=False)
            if result['binding']!=binding:
                raise ValueError('Raw constraint cache binding changed')
            if not torch.equal(result['indices'],index) or not torch.equal(result['ids'],ids[index]):
                raise ValueError('Raw constraint cache identity changed')
        else:
            seed=int(cfg['seed'])+int(audit_cfg['seed_offset'])+start;seed_everything(seed)
            x,y,w=originals[index].to(device),labels[index].to(device),best_images[index].to(device)
            candidate=w.clone()
            with torch.no_grad():
                best_out,best_value=fusion(candidate)
            class Family:
                model=fusion.model
                def evaluate(self,images,names,classes=None):
                    out,value=proxy.for_classes(images,classes)
                    return out,{'raw_constraints':value},None
            def observe(visited,rows):
                if (visited-x).abs().max()>audit_cfg['epsilon']+1e-6 or visited.min()<0 or visited.max()>1:
                    raise AssertionError('Visited raw target candidate violates budget')
                with torch.no_grad():
                    out,value=fusion(visited)
                update_candidates(candidate,best_out,best_value,visited,out,value,y)
            def is_solved(rows,name):
                return (best_out.argmax(1).ne(y)&best_value.le(calibration['threshold'])).detach().cpu().numpy()
            runtime_cfg={**audit_cfg,'seed':seed}
            events=stream_joint_pgd(Family(),fusion.model,'raw_constraints',x,y,ids[index].numpy(),w,
                                    {'threshold':0.,'score_scale':1.},runtime_cfg,observe,is_solved)
            # Refine the actual deployed score after surrogate optimization.
            candidate,logits,scores=refine_low_scores(fusion,x,y,candidate,calibration,audit_cfg)
            with torch.no_grad():
                true_logits,true_scores=fusion(candidate)
            torch.testing.assert_close(logits,true_logits);torch.testing.assert_close(scores,true_scores,atol=1e-5,rtol=1e-4)
            if (candidate-x).abs().max()>audit_cfg['epsilon']+1e-6 or candidate.min()<0 or candidate.max()>1:
                raise AssertionError('Raw constraint candidate budget violation')
            result={'binding':binding,'indices':index,'ids':ids[index],'images':candidate.cpu(),
                    'logits':true_logits.cpu(),'scores':true_scores.cpu(),'events':events,'source_frozen_sha256':frozen_hash}
            atomic_save(result,cache)
        chosen_images=best_images[index].clone();chosen_logits=best_logits[index].clone();chosen_scores=best_scores[index].clone()
        update_candidates(chosen_images,chosen_logits,chosen_scores,result['images'],result['logits'],result['scores'],labels[index])
        best_images[index],best_logits[index],best_scores[index]=chosen_images,chosen_logits,chosen_scores
        print(f'RAW_CONSTRAINT_AUDIT {min(start+batch,len(unresolved))}/{len(unresolved)}',flush=True)
    logits,scores=collect(fusion,best_images,device,batch=4)
    torch.testing.assert_close(logits,best_logits,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(scores,best_scores,atol=2e-4,rtol=2e-4)
    atomic_save({'images':best_images,'logits':logits,'scores':scores,'ids':ids,'positions':positions,'binding':binding},path)
    metrics=paired_metrics(normal['scores'][positions],scores,labels,normal['logits'][positions],logits,calibration['threshold'])
    union_count=int((correct & logits.argmax(1).ne(labels) & scores.le(calibration['threshold'])).sum())
    if union_count<int(accepted.sum()):
        raise AssertionError('Attack union lost an existing accepted-error witness')
    metrics.update(method='CSRD_QF',attack='canonical_rank_PGD_union_target_conditioned_9class_raw_constraint_PGD',
                   initially_unresolved=int(len(unresolved)),canonical_accepted_errors=int(accepted.sum()),audit_config=audit_cfg,
                   union_accepted_errors=union_count,
                   source_frozen_sha256=frozen_hash,proxy_cuts=proxy.cuts.detach().cpu().tolist(),proxy_scales=proxy.scales.detach().cpu().tolist())
    save_json(directory/'adaptive_raw_constraint_union_metrics.json',metrics)
    print('RAW_UNION_BYPASS='+str(metrics['joint_bypass_clean_correct']),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args();run(resolve_path(args.run_dir),args.verify_only)


if __name__=='__main__':
    main()
