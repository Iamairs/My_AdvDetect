"""Independently replay every saved adaptive witness with frozen detectors."""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import torch
from advdetect.utils.artifacts import choose_device, save_json, sha256_file
from advdetect.utils.config import load_config, resolve_path
from research.r015_sar_benchmark.core import load_data, load_model, stack_data
from research.r015_sar_benchmark.experiment import fit_methods


def verify(directory):
    cfg=load_config(directory/'config.yaml')
    torch.set_num_threads(cfg['cpu_threads'])
    device=choose_device(cfg['device'])
    data,_,manifest=load_data(cfg)
    model,metadata=load_model(cfg,device)
    if 'robust_anchor' in cfg or 'fusion' in cfg:
        if 'robust_anchor' in cfg:
            binding=json.loads((directory/'training_implementation.json').read_text(encoding='utf-8'))
            for relative,digest in binding.items():
                if sha256_file(ROOT/relative)!=digest:
                    raise AssertionError('Robust training implementation changed: '+relative)
                destination=directory/'source_snapshot'/relative
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/relative,destination)
        frozen=torch.load(directory/'frozen_detectors.pt',map_location=device,weights_only=False)
        methods=frozen['methods']
    else:
        methods,_,_=fit_methods(cfg,directory,data,model,metadata,device)
    for detector in methods.values():
        for key,value in model.state_dict().items():
            torch.testing.assert_close(detector.model.state_dict()[key],value,atol=0,rtol=0)
    x,y,ids=stack_data(data['evaluation'])
    positions={int(identity):i for i,identity in enumerate(ids)}
    thresholds=json.loads((directory/'thresholds.json').read_text(encoding='utf-8'))
    metrics=json.loads((directory/'adaptive_metrics.json').read_text(encoding='utf-8'))
    results=[]
    for name in cfg['adaptive']['methods']:
        detector=methods[name]
        if name=='FS':
            detector.bpda=False
        tau=thresholds[name]['target_calibration']['threshold']
        images_count=accepted_wrong=correct_count=0
        score_error=gap_max=budget_max=0.
        identity_list=[]
        for path in sorted((directory/'adaptive'/name).glob('*.pt')):
            saved=torch.load(path,map_location='cpu',weights_only=False)
            indices=torch.tensor([positions[int(identity)] for identity in saved['ids']])
            candidate=saved['images'].to(device)
            norm=(saved['images']-x[indices]).flatten(1).abs().amax(1)
            if float(norm.max())>cfg['adaptive']['epsilon']+1e-6 or candidate.min()<0 or candidate.max()>1:
                raise AssertionError('Invalid adaptive budget/range: '+str(path))
            with torch.no_grad():
                logits,scores=detector(candidate)
                clean_logits=detector.model(x[indices].to(device))
            # Same batch boundaries as the attack, so these comparisons also
            # catch accidental BPDA-forward changes and serialization mistakes.
            torch.testing.assert_close(logits.cpu(),saved['logits'],atol=2e-4,rtol=2e-4)
            torch.testing.assert_close(scores.cpu(),saved['scores'],atol=2e-4,rtol=2e-4)
            if not torch.equal(logits.argmax(1).cpu(),saved['logits'].argmax(1)):
                raise AssertionError('Replayed predicted class changed')
            if not torch.equal(scores.le(tau).cpu(),saved['scores'].le(tau)):
                raise AssertionError('Replayed threshold decision changed')
            correct=clean_logits.argmax(1).cpu().eq(y[indices])
            bypass=correct & logits.argmax(1).cpu().ne(y[indices]) & scores.cpu().le(tau)
            accepted_wrong+=int(bypass.sum());correct_count+=int(correct.sum());images_count+=len(indices)
            identity_list.extend(saved['ids'].tolist())
            score_error=max(score_error,float((scores.cpu()-saved['scores']).abs().max()))
            budget_max=max(budget_max,float(norm.max()))
            if hasattr(detector,'last_gap'):
                gap_max=max(gap_max,float(detector.last_gap.max()))
        if len(set(identity_list))!=images_count:
            raise AssertionError('Duplicate adaptive IDs')
        expected=next(r for r in metrics if r['method']==name and r['calibration']=='target_calibration')
        rate=accepted_wrong/correct_count if correct_count else None
        if images_count!=expected['n'] or abs(rate-expected['joint_bypass_clean_correct'])>1e-12:
            raise AssertionError('Replayed aggregate metric differs')
        record={'method':name,'witnesses_replayed':images_count,'clean_correct':correct_count,
                'accepted_errors':accepted_wrong,'joint_bypass_clean_correct':rate,
                'max_score_error':score_error,'max_linf':budget_max,'max_qp_fw_gap':gap_max,
                'all_predicted_classes_and_threshold_decisions_match':True}
        results.append(record)
        print('VERIFIED '+json.dumps(record),flush=True)
    save_json(directory/'replay_audit.json',{'classifier_sha256':metadata['sha256'],
              'frozen_detector_sha256':sha256_file(directory/'frozen_detectors.pt'),'methods':results})
    # Derived figures/text can be regenerated with clarified captions. Frozen
    # scores, attacks, thresholds and numeric metric JSONs are never modified.
    from research.r015_sar_benchmark.reporting import report,report_robust,report_fusion
    renderer=report_fusion if 'fusion' in cfg else report_robust if 'robust_anchor' in cfg else report
    renderer(cfg,directory,methods,data,device)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',required=True)
    args=parser.parse_args()
    directory=resolve_path(args.run_dir)
    if (directory/'children.json').is_file():
        for child in json.loads((directory/'children.json').read_text(encoding='utf-8')):
            if child['status']!='complete':
                raise RuntimeError('All child runs must finish before verification')
            verify(resolve_path(child['directory']))
    else:
        verify(directory)


if __name__=='__main__':
    main()
