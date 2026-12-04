"""Recover union assembly from a changed CUDA batch context, without rerunning attacks."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch
from advdetect.utils.artifacts import choose_device,save_json,sha256_file,stable_hash
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import load_data,stack_data,paired_metrics
from research.r015_sar_benchmark.experiment import atomic_save,collect
from research.r013_lr_resnet18_sweep.core import update_candidates
from research.r015_sar_benchmark.raw_attack import RawAcceptanceProxy
from scripts.studies.sar_benchmark.resume_robust import prime_budget


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);args=parser.parse_args()
    directory=resolve_path(args.run_dir);read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    cfg=load_config(directory/'config.yaml');audit=load_config('configs/experiments/studies/sar_benchmark/fusion_raw_attack.yaml')
    source=read(directory/'raw_constraint_source.json')
    for relative,key in [('scripts/studies/sar_benchmark/audit_fusion_raw_attack.py','script_sha256'),
                         ('research/r015_sar_benchmark/raw_attack.py','proxy_source_sha256'),
                         ('src/advdetect/attacks/adaptive/streaming.py','streaming_attack_source_sha256')]:
        if sha256_file(ROOT/relative)!=source[key]:raise AssertionError('Attack source changed')
    if audit!=source['audit_config']:raise AssertionError('Audit config changed')
    if sha256_file(directory/'frozen_detectors.pt')!=source['frozen_detector_sha256']:raise AssertionError('Detector changed')
    if sha256_file(directory/'thresholds.json')!=source['thresholds_sha256']:raise AssertionError('Thresholds changed')
    if sha256_file(directory/'normal_scores.pt')!=source['normal_scores_sha256']:raise AssertionError('Normal scores changed')
    device=choose_device(cfg['device']);torch.set_num_threads(cfg['cpu_threads'])
    frozen=torch.load(directory/'frozen_detectors.pt',map_location=device,weights_only=False)
    if frozen['config_sha256']!=stable_hash(cfg):raise AssertionError('Frozen config changed')
    methods=frozen['methods'];fusion=methods['CSRD_QF'].eval().requires_grad_(False)
    data,_,_=load_data(cfg);all_x,all_y,_=stack_data(data['evaluation'])
    canonical=torch.load(directory/'scores/adaptive_CSRD_QF.pt',map_location='cpu',weights_only=False)
    normal=torch.load(directory/'normal_scores.pt',map_location='cpu',weights_only=False)['scores']['CSRD_QF']['evaluation']
    calibration=read(directory/'thresholds.json')['CSRD_QF']['target_calibration'];tau=calibration['threshold']
    positions=canonical['positions'];originals=all_x[positions];labels=all_y[positions]
    prime_budget(methods,originals[:1].to(device),cfg['fusion']['solver_max_iter'])
    payloads=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((directory/'adaptive/CSRD_QF').glob('*.pt'))]
    best_images=torch.cat([p['images'] for p in payloads]);ids=torch.cat([p['ids'] for p in payloads])
    if not torch.equal(ids,canonical['ids']):raise AssertionError('Canonical IDs changed')
    best_logits,best_scores=canonical['logits'].clone(),canonical['scores'].clone()
    correct=normal['logits'][positions].argmax(1).eq(labels)
    accepted=correct & best_logits.argmax(1).ne(labels) & best_scores.le(tau)
    unresolved=torch.where(correct & ~accepted)[0]
    binding=stable_hash({'source_binding':source,'canonical_sha256':sha256_file(directory/'scores/adaptive_CSRD_QF.pt')})
    batch=int(audit['batch_size']);cache_audits=[]
    for start in range(0,len(unresolved),batch):
        index=unresolved[start:start+batch];path=directory/'adaptive_raw_constraints_QF'/f'{start:05d}.pt'
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved['binding']!=binding or not torch.equal(saved['indices'],index) or not torch.equal(saved['ids'],ids[index]):
            raise AssertionError('Raw cache binding/IDs changed')
        with torch.no_grad():out,value=fusion(saved['images'].to(device))
        out,value=out.cpu(),value.cpu()
        torch.testing.assert_close(out,saved['logits'],atol=2e-4,rtol=2e-4)
        torch.testing.assert_close(value,saved['scores'],atol=2e-4,rtol=2e-4)
        if not torch.equal(out.argmax(1),saved['logits'].argmax(1)) or not torch.equal(value.le(tau),saved['scores'].le(tau)):
            raise AssertionError('Raw cache decisions changed under original batch context')
        cache_audits.append({'cache':str(path),'sha256':sha256_file(path),'n':len(index),
                             'max_logit_error':float((out-saved['logits']).abs().max()),
                             'max_score_error':float((value-saved['scores']).abs().max())})
        images,logits,scores=best_images[index].clone(),best_logits[index].clone(),best_scores[index].clone()
        update_candidates(images,logits,scores,saved['images'],saved['logits'],saved['scores'],labels[index])
        best_images[index],best_logits[index],best_scores[index]=images,logits,scores
    logits,scores=collect(fusion,best_images,device,batch=4)
    # Do not weaken numerical assertions in the original attack script. Verify
    # each original context above, then require identical operational decisions
    # when the final union is scored using one uniform deployment batch size.
    if not torch.equal(logits.argmax(1),best_logits.argmax(1)) or not torch.equal(scores.le(tau),best_scores.le(tau)):
        raise AssertionError('Batch-context change affected a deployed decision')
    if (best_images-originals).abs().max()>audit['epsilon']+1e-6 or best_images.min()<0 or best_images.max()>1:
        raise AssertionError('Union violates attack budget')
    atomic_save({'images':best_images,'logits':logits,'scores':scores,'ids':ids,'positions':positions,'binding':binding},
                directory/'scores/adaptive_union_CSRD_QF.pt')
    metrics=paired_metrics(normal['scores'][positions],scores,labels,normal['logits'][positions],logits,tau)
    union_count=int((correct & logits.argmax(1).ne(labels) & scores.le(tau)).sum())
    if union_count<int(accepted.sum()):raise AssertionError('Union lost accepted-error witnesses')
    proxy=RawAcceptanceProxy(fusion,tau,audit['interior_margin']).to(device)
    metrics.update(method='CSRD_QF',attack='canonical_rank_PGD_union_target_conditioned_9class_raw_constraint_PGD',
                   initially_unresolved=len(unresolved),canonical_accepted_errors=int(accepted.sum()),audit_config=audit,
                   union_accepted_errors=union_count,source_frozen_sha256=source['frozen_detector_sha256'],
                   proxy_cuts=proxy.cuts.cpu().tolist(),proxy_scales=proxy.scales.cpu().tolist())
    save_json(directory/'adaptive_raw_constraint_union_metrics.json',metrics)
    save_json(directory/'raw_union_batch_context_recovery.json',{
        'reason':'strict union assembly failed after changing CUDA batch context for two inputs',
        'recovery_source_sha256':sha256_file(Path(__file__)),'original_cache_replays':cache_audits,
        'uniform_final_batch_size':4,'max_context_logit_difference':float((logits-best_logits).abs().max()),
        'max_context_score_difference':float((scores-best_scores).abs().max()),
        'all_classes_and_threshold_decisions_unchanged':True,'attack_images_modified':False,
        'frozen_detectors_thresholds_and_canonical_results_modified':False})
    print('RAW_UNION_BATCH_CONTEXT_RECOVERED='+str(metrics['joint_bypass_clean_correct']),flush=True)


if __name__=='__main__':main()
