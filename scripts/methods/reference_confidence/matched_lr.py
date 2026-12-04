"""事后将LR实际正常误报对齐工程组合，给予LR更严格阈值和额外攻击预算。"""
from pathlib import Path
import argparse
from copy import deepcopy
import gc
import json
import os
import sys
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from scripts.studies.conditional_innovation.run_stream_confirmation import setup,run as stream_run,atomic_torch
from scripts.studies.conditional_innovation.audit_stream_confirmation import run as pixel_audit,interval


def threshold_spec(source):
    normal=torch.load(source/'normal_data.pt',weights_only=False,map_location='cpu')
    old=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    config=load_config(source/'config.yaml');primary=config['stream_confirmation']['primary_mode']
    values=normal['clean']['scores']['lr'];n=len(values)
    rejected=int((normal['clean']['scores'][primary]>old[primary]['threshold']).sum())
    if not 0<rejected<n:raise ValueError('Matched check requires an interior observed FPR')
    threshold=float(np.sort(values)[n-rejected-1])
    if threshold>=old['lr']['threshold']:raise ValueError('This LR-favorable check requires a stricter LR threshold')
    if int((values>threshold).sum())!=rejected:raise ValueError('Score ties prevent exact deterministic FPR matching')
    spec={'threshold':threshold,'observed_normal_fpr':rejected/n,'normal_rejected':rejected,'normal_n':n,
        'original_lr_threshold':old['lr']['threshold'],'normal_evaluation_ids':normal['evaluation_ids'],
        'primary_mode':primary,'source':str(source),'source_normal_data_sha256':sha256_file(source/'normal_data.pt'),
        'scope':'posthoc normal-evaluation operating point, favorable sensitivity check for LR; not an independently calibrated deployment policy'}
    return spec


def prepare(source,directory,config,spec):
    if directory.resolve()==source.resolve():raise ValueError('Sensitivity must use a new run')
    original_hashes={name:sha256_file(source/name) for name in ('inputs.pt','common_pool.pt','calibration.json','frozen_setup.json')}
    exp,family=setup(config,directory)
    data=torch.load(source/'inputs.pt',weights_only=True,map_location='cpu')
    prior=torch.load(source/'common_pool.pt',weights_only=False,map_location='cpu')
    threshold=spec['threshold'];index=prior['names'].index('lr');n=len(prior['ids'])
    lr=deepcopy(data['thresholds']['lr']);lr.update(threshold=threshold,target_fpr=spec['observed_normal_fpr'],rank=None,
        calibration_source='posthoc_normal_evaluation_matching',matched_fpr_spec=spec)
    # The original calibration remains recorded separately; its FPR under this stricter point is not 4.9%.
    normal=torch.load(source/'normal_data.pt',weights_only=False,map_location='cpu')
    lr['empirical_calibration_fpr']=float((normal['calibration']['scores']['lr']>threshold).mean())
    data['thresholds']['lr']=lr
    audit=json.loads((source/'independent_audit.json').read_text(encoding='utf-8'))
    details=json.loads((Path(audit['directory'])/'capture_details.json').read_text(encoding='utf-8'))
    for item in details['lr']:
        row=item['row']
        if item['score']>threshold:
            prior['success'][row,index]=False;prior['witness_scores'][row,index]=np.inf
            prior['witnesses'][row,index]=prior['originals'][row]
            prior['captures'].pop(f'{row}/lr',None)
        else:prior['witness_scores'][row,index]=item['score']
    before=int(prior['success'][:,index].sum())
    # Revisit all retained original contexts at the new LR threshold. Other methods already saw these points.
    seeds=[(value['images'],value['rows']) for value in torch.load(source/'common_pool.pt',weights_only=False,map_location='cpu')['captures'].values()]
    seeds.append((data['warm'],torch.arange(n)))
    if (source/'ordinary_autoattack.pt').is_file():
        seeds.append((torch.load(source/'ordinary_autoattack.pt',weights_only=True,map_location='cpu')['images'],torch.arange(n)))
    with torch.no_grad():
        for images,positions in seeds:
            # Preserve each source capture context; large warm-start blocks used the original scoring batch size.
            batch=config['stream_confirmation']['scoring_batch_size']
            for begin in range(0,len(images),batch):
                x=images[begin:begin+batch].to(exp.device);rows=positions[begin:begin+batch]
                logits,scores,_=family.evaluate(x,['lr']);values=scores['lr'].cpu()
                for local,row in enumerate(rows.tolist()):
                    if not prior['success'][row,index] and logits[local].argmax().cpu()!=prior['labels'][row] and values[local]<=threshold:
                        prior['success'][row,index]=True;prior['witnesses'][row,index]=x[local].cpu();prior['witness_scores'][row,index]=float(values[local])
                        prior['captures'][f'{row}/lr']={'images':x.cpu().clone(),'rows':rows.clone(),'position':local}
    inherited_events=len(prior['events'])
    prior['completed_rows']={phase:{name:[] if name=='lr' else list(range(n)) for name in prior['names']} for phase in ('pgd','apgd','square')}
    atomic_torch(data,directory/'inputs.pt');atomic_torch(prior,directory/'common_pool.pt')
    save_json(directory/'calibration.json',data['thresholds'])
    save_json(directory/'threshold_provenance.json',{**spec,'source_pool_sha256':original_hashes['common_pool.pt'],
        'lr_valid_source_witnesses_at_new_threshold':before,'lr_successes_after_retained_seed_replay':int(prior['success'][:,index].sum()),
        'inherited_event_count':inherited_events,'additional_budget':'Only LR gets extra PGD/APGD/Square; every newly searched candidate is cross-scored for unresolved methods.',
        'normal_holdout_for_threshold_choice':False,'primary_score_and_threshold_changed':False})
    save_json(directory/'study_splits.json',{'joint_ids':prior['ids'].tolist(),'source_confirmation':str(source),
        'scope':'Same64 posthoc sensitivity; no new normal evaluation or method selection data'})
    for name,digest in original_hashes.items():
        if sha256_file(source/name)!=digest:raise ValueError('Source artifact changed')
    save_json(directory/'prepared.json',{'source':str(source),'source_pool_sha256':original_hashes['common_pool.pt'],
        'threshold':threshold,'wrapper_sha256':sha256_file(Path(__file__))})


def audit_sensitivity(source,directory,config):
    parent=resolve_path(config['matched_lr_sensitivity']['source_run']);spec=threshold_spec(parent)
    provenance=json.loads((source/'threshold_provenance.json').read_text(encoding='utf-8'))
    for name,value in spec.items():
        if provenance[name]!=value:raise ValueError('Posthoc threshold provenance changed: '+name)
    data=torch.load(source/'inputs.pt',weights_only=True,map_location='cpu')
    original=torch.load(parent/'inputs.pt',weights_only=True,map_location='cpu')
    for name in ('ids','labels','originals'):torch.testing.assert_close(data[name],original[name],rtol=0,atol=0)
    for name,value in original['thresholds'].items():
        if name!='lr' and data['thresholds'][name]!=value:raise ValueError('Frozen primary/reference threshold changed')
    if data['thresholds']['lr']['threshold']!=spec['threshold']:raise ValueError('Matched LR point changed')
    auditor=ROOT/'scripts/studies/conditional_innovation/audit_stream_confirmation.py'
    (directory/'pixel_auditor_snapshot.py').write_bytes(auditor.read_bytes())
    pixel_audit(source,directory,config)
    result=json.loads((directory/'audit.json').read_text(encoding='utf-8'))
    result['matched_lr_threshold_provenance']=provenance;result['matched_lr_auditor_sha256']=sha256_file(Path(__file__))
    result['normal_evaluation_at_matched_point']={'lr':{'rejected':spec['normal_rejected'],'n':spec['normal_n'],
        'fpr':spec['observed_normal_fpr'],'fpr_interval95':None,
        'interval_note':'Same normal sample selected this threshold; no independent binomial interval is claimed.'},
        'scope':'Original1000 audited normal rows reused for posthoc matching; not fresh threshold validation'}
    save_json(directory/'audit.json',result);save_json(source/'independent_audit.json',result)
    paired=json.loads((source/'paired_comparisons.json').read_text(encoding='utf-8'))['lr']
    n=len(data['ids']);primary=spec['primary_mode']
    lines=['# LR实际正常误报对齐：事后敏感性检查','',
        '使用原确认的同一1000正常评价图，将LR阈值下调到与冻结组合相同的实际误报水平。此步骤对LR有利，但属于事后使用评价数据定点，不能当作新的独立校准方法。组合的分数和阈值始终不变。','',
        f"正常误报：LR与组合均{spec['normal_rejected']}/{spec['normal_n']}；LR原阈值{spec['original_lr_threshold']:.8f}，新阈值{spec['threshold']:.8f}。",'',
        '| 方法 | 追加共同候选后的独立核验绕过 |','|---|---:|']
    for name,item in result['methods'].items():lines.append(f"| {name} | {item['verified']}/{n} |")
    lines+=['','LR额外获得全部9目标PGD/APGD及Square预算；新搜索候选同时检查其他尚未绕过方法。其余方法继承原完整搜索，不删除原成功见证。','',
        '逐图描述性配对比较（LR减组合，百分点需要乘100；未重采样正常阈值选择过程）：','','```json',json.dumps(paired,ensure_ascii=False,indent=2),'```','',
        '所有保留见证均按各自实际阈值独立重放。有限搜索未找到绕过不构成鲁棒证书。']
    (source/'matched_fpr_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(parent/'matched_lr_sensitivity_link.json',{'run':str(source),'audit':str(directory),'report':str(source/'matched_fpr_report.md'),
        'primary_mode':primary,'primary_verified':result['methods'][primary]['verified'],'matched_lr_verified':result['methods']['lr']['verified'],
        'n':n,'both_observed_normal_fpr':spec['observed_normal_fpr'],'paired_lr_minus_primary':paired,
        'scope':'posthoc sensitivity with LR-favorable threshold choice; frozen primary unchanged; additional candidate union'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--run-dir');group.add_argument('--audit-run');group.add_argument('--resume')
    args=parser.parse_args()
    if args.resume:
        import psutil
        directory=resolve_path(args.resume);config=load_config(directory/'config.yaml')
        if config['stream_confirmation']['phase']!='matched_lr_sensitivity64':raise ValueError('Not a matched LR sensitivity run')
        pid=json.loads((directory/'worker.json').read_text(encoding='utf-8'))['pid']
        if psutil.pid_exists(pid) and 'matched_lr.py' in ' '.join(psutil.Process(pid).cmdline()):raise ValueError('Matched LR worker still alive; do not duplicate')
        metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
        if metadata['status']=='complete':raise ValueError('Run already complete')
        if (directory/'wrapper_snapshot.py').read_bytes()!=Path(__file__).read_bytes():raise ValueError('Frozen wrapper changed; cannot silently resume')
        source=resolve_path(config['matched_lr_sensitivity']['source_run']);spec=threshold_spec(source)
        history=metadata.get('previous_failures',[])+[{'status':metadata['status'],'error':metadata.get('error')}]
        finish_run(directory,'running',previous_failures=history,error=None)
        print('RUN_DIRECTORY='+str(directory),flush=True)
    else:
        source=resolve_path(args.audit_run or args.run_dir)
        if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Source incomplete')
        config=load_config(source/'config.yaml')
    if args.audit_run:
        directory=create_run(config,'matched-lr-audit');print('AUDIT_DIRECTORY='+str(directory),flush=True)
    elif not args.resume:
        audit=json.loads((source/'independent_audit.json').read_text(encoding='utf-8'))
        if audit['phase']!='independent_confirmation64' or sha256_file(source/'common_pool.pt')!=audit['source_pool_sha256']:raise ValueError('Source audit missing or stale')
        spec=threshold_spec(source);config=deepcopy(config);config['output_root']='outputs/reference_confidence'
        config['stream_confirmation'].update(phase='matched_lr_sensitivity64',scope='posthoc_fpr_matched_lr_extra_budget; frozen engineering primary unchanged')
        config['matched_lr_sensitivity']={'source_run':str(source),'scope':spec['scope']}
        directory=create_run(config,'matched-lr-sensitivity');print('RUN_DIRECTORY='+str(directory),flush=True)
    if not args.resume:(directory/'wrapper_snapshot.py').write_bytes(Path(__file__).read_bytes())
    save_json(directory/'worker.json',{'pid':os.getpid()})
    try:
        if args.audit_run:audit_sensitivity(source,directory,config)
        else:
            if not (directory/'prepared.json').is_file():prepare(source,directory,config,spec)
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            stream_run(config,directory)
        finish_run(directory,'complete')
    except BaseException as exc:
        finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
