"""独立重载R010成功见证，并分析固定参照下输出接受区与错误类别的重叠。"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from research.r010_conditional_innovation import ConditionalLogitInnovation
from research.r010_conditional_innovation.heteroscedastic import HeteroscedasticInnovation
from research.r010_conditional_innovation.controls import ConfidenceControls
from research.r010_conditional_innovation.geometry import minimum_wrong_output_scores
from research.r008_robust_anchor.detector import class_margin
from scripts.common.fetch_robust_anchor import load_anchor


def run(source,directory,config):
    if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Probe not complete')
    origin=json.loads((source/'source_state.json').read_text(encoding='utf-8'));ordinary=resolve_path(origin['ordinary_source'])
    if sha256_file(ordinary/'innovation_state.pt')!=origin['state_sha256']:raise ValueError('Innovation state changed')
    saved=torch.load(ordinary/'innovation_state.pt',map_location='cpu',weights_only=True)
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Innovation implementation changed: '+name)
    exp=Experiment(config,directory);cfg=config['conditional_innovation']
    if saved['binding']!=exp.binding:raise ValueError('Classifier/data identity differs')
    if sha256_file(resolve_path(config['anchor']['checkpoint']))!=saved['anchor_sha256']:raise ValueError('Anchor weight changed')
    extra_kwargs={'variance_hidden':saved['state']['variance_hidden'],'log_variance_bound':saved['state']['log_variance_bound']} if 'variance_head' in saved['state'] else {}
    variant=HeteroscedasticInnovation if extra_kwargs else ConditionalLogitInnovation
    method=variant(exp.model,load_anchor(config).to(exp.device),10,512,cfg['feature_module'],cfg['ridge'],cfg['covariance_shrinkage'],**extra_kwargs).to(exp.device);method.restore(saved['state'])
    controls=ConfidenceControls().to(exp.device);control_state=json.loads((source/'control_state.json').read_text(encoding='utf-8'))
    if sha256_file(ROOT/'research/r010_conditional_innovation/controls.py')!=control_state['source_sha256']:raise ValueError('Confidence control changed')
    controls.mean.copy_(torch.tensor(control_state['mean'],device=exp.device));controls.std.copy_(torch.tensor(control_state['std'],device=exp.device))
    lr=load_verified_legacy_lr(exp,config,resolve_path(config['robust_anchor_study']['source_saliency_run']))
    thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
    pool=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True)
    original=torch.stack([exp.data['test'].source[int(i)][0] for i in pool['ids']]);labels=torch.tensor([exp.data['test'].source[int(i)][1] for i in pool['ids']])
    torch.testing.assert_close(original,pool['originals']);torch.testing.assert_close(labels,pool['labels'])
    def outputs(images):
        holder=[]
        def capture(module,args):holder.append(args[0])
        handle=method.anchor.get_submodule(method.feature_module).register_forward_pre_hook(capture)
        try:aux=method.anchor(images)
        finally:handle.remove()
        logits=method.model(images);raw=method.raw_from_cache(logits,aux,holder[0]);center=method.predict(holder[0])+method.residual_mean
        return logits,aux,raw,center,holder[0]
    verified={};rows=[];analysis={};witness_features={}
    with torch.no_grad():
        f0,a0,r0,h0,z0=outputs(original.to(exp.device))
        if not f0.argmax(1).cpu().eq(labels).all():raise ValueError('Original not correct')
        bounds0=minimum_wrong_output_scores(h0,method.residual_covariance,labels.to(exp.device))
        if isinstance(method,HeteroscedasticInnovation):bounds0.update(method.fixed_reference_geometry(z0,labels.to(exp.device)))
        for j,name in enumerate(pool['names']):
            x=pool['witnesses'][:,j].to(exp.device);f,a,raw,h,z=outputs(x)
            if name=='lr':score=lr.score(x)
            elif name in method.modes:score=method.score_from_raw(raw,name)
            else:score=controls.scores(f,raw)[name]
            distance=(x-original.to(exp.device)).flatten(1).abs().amax(1)
            good=f.argmax(1).ne(labels.to(exp.device))&score.le(thresholds[name]['threshold'])
            good&=distance.le(cfg['probe_attack']['epsilon']+1e-6)&torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(score)
            good&=x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
            recorded=pool['success'][:,j].to(exp.device)
            if (recorded&~good).any():raise AssertionError('Invalid innovation witness: '+name)
            verified[name]={'recorded':int(recorded.sum()),'verified':int((recorded&good).sum()),'n':len(x)}
            witness_features[name]={'logits':f.cpu(),'auxiliary':a.cpu(),'features':z.cpu(),'recorded':recorded.cpu()}
            if name in ['residual_mse','residual_white','directional','directional_abs','fusion_directional',*getattr(method,'extra_modes',())]:
                correct_reference=h.argmax(1).eq(labels.to(exp.device))
                analysis[name]={'accepted_wrong_while_regressed_reference_still_correct':int((recorded&correct_reference).sum()),
                    'accepted_wrong_while_original_anchor_still_correct':int((recorded&a.argmax(1).eq(labels.to(exp.device))).sum()),
                    'regressed_reference_label_unchanged':int((recorded&h.argmax(1).eq(h0.argmax(1))).sum())}
                if name in ['residual_mse','residual_white']:
                    clean_score=method.score_from_raw(r0,name)
                    analysis[name]['accepted_wrong_residual_no_larger_than_original']=int((recorded&score.le(clean_score)).sum())
                if isinstance(method,HeteroscedasticInnovation):
                    ratio=(method.sigma(z)/method.sigma(z0)).mean(1)
                    analysis[name]['mean_sigma_ratio_on_recorded']=float(ratio[recorded].mean()) if recorded.any() else None
                    analysis[name]['sigma_increased_over2x']=int((recorded&ratio.gt(2)).sum())
                for i in recorded.nonzero().flatten().tolist():
                    c=int(f[i].argmax());label=int(labels[i]);row={'method':name,'id':int(pool['ids'][i]),'true':label,'adversarial_class':c,
                        'score':float(score[i]),'threshold':thresholds[name]['threshold'],'reference_correct_after':bool(correct_reference[i]),
                        'weak_wrong_class_margin':float(class_margin(f[i:i+1],torch.tensor([c],device=exp.device))[0]),
                        'regressed_wrong_class_margin':float(class_margin(h[i:i+1],torch.tensor([c],device=exp.device))[0]),
                        'weak_logit_shift':float((f[i]-f0[i]).norm()),'regressed_logit_shift':float((h[i]-h0[i]).norm())}
                    if name in bounds0:row['fixed_original_reference_min_wrong_output_score']=float(bounds0[name][i])
                    rows.append(row)
            print(name,verified[name],flush=True)
    support=resolve_path(saved['source_support_run']);cache=torch.load(support/'feature_cache.pt',map_location='cpu',weights_only=True)['clean']
    cpu=variant(classes=10,dimension=512,feature_module=cfg['feature_module'],ridge=cfg['ridge'],shrinkage=cfg['covariance_shrinkage'],**extra_kwargs);cpu.restore(saved['state'])
    with torch.no_grad():
        center=cpu.predict(cache['features'])+cpu.residual_mean;bounds=minimum_wrong_output_scores(center,cpu.residual_covariance,cache['labels'])
        if isinstance(cpu,HeteroscedasticInnovation):bounds.update(cpu.fixed_reference_geometry(cache['features'],cache['labels']))
    clean_correct=cache['logits'].argmax(1).eq(cache['labels']);geometry={}
    for name,values in bounds.items():
        tau=thresholds[name]['threshold'];v=values[clean_correct]
        geometry[name]={'normal_correct_n':int(clean_correct.sum()),'fixed_reference_output_acceptance_overlaps_wrong_class_fraction':float(v.le(tau).float().mean()),
            'threshold':tau,'min_boundary_score_quantiles':torch.quantile(v.double(),torch.tensor([.05,.5,.95],dtype=torch.double)).tolist()}
    result={'source':str(source),'directory':str(directory),'methods':verified,'mechanism':analysis,'normal_output_geometry':geometry,
        'scope':'output-score-space overlap with reference fixed; does not prove pixel-space reachability or robust radius; valid recorded pixel attacks independently reloaded',
        'hashes':{'pool':sha256_file(source/'common_pool.pt'),'state':origin['state_sha256'],'audit':sha256_file(Path(__file__)),
            'geometry':sha256_file(ROOT/'research/r010_conditional_innovation/geometry.py')}}
    save_json(directory/'audit_and_geometry.json',result);save_json(directory/'witness_geometry.json',rows);save_json(source/'independent_audit.json',result)
    torch.save({'ids':pool['ids'],'labels':labels,'original':{'logits':f0.cpu(),'auxiliary':a0.cpu(),'features':z0.cpu()},
        'methods':witness_features,'binding':exp.binding,'anchor_sha256':saved['anchor_sha256'],'source_pool_sha256':result['hashes']['pool'],
        'scope':'only independently verified retained candidates; not full attack trajectories or independent test samples'},directory/'witness_features.pt')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml');directory=create_run(config,'innovation-audit-geometry')
    print('AUDIT_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
