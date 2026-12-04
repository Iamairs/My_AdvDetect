"""独立重载流式攻击的原始批次上下文、数据身份、阈值与正常评价。"""
from pathlib import Path
import argparse
import json
import inspect
import sys
import numpy as np
import torch
from scipy.stats import beta

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from scripts.studies.conditional_innovation.run_stream_confirmation import setup,collect


def interval(k,n):
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def run(source,directory,config):
    if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status']!='complete':raise ValueError('Source run not complete')
    exp,family=setup(config,directory)
    asset=resolve_path(config['anchor']['checkpoint']).with_suffix('.json')
    asset_info=json.loads(asset.read_text(encoding='utf-8'))
    architecture=Path(inspect.getsourcefile(family.detector.anchor.__class__))
    if sha256_file(architecture)!=asset_info['architecture_sha256']:raise ValueError('External reference architecture source changed')
    frozen=json.loads((source/'frozen_setup.json').read_text(encoding='utf-8'))
    if json.loads((directory/'frozen_setup.json').read_text(encoding='utf-8'))!=frozen:raise ValueError('Frozen setup changed')
    pool=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=False)
    data=torch.load(source/'inputs.pt',map_location='cpu',weights_only=True)
    ids=pool['ids'];reference=torch.stack([exp.data['test'].source[int(i)][0] for i in ids]);labels=torch.tensor([exp.data['test'].source[int(i)][1] for i in ids])
    torch.testing.assert_close(reference,pool['originals']);torch.testing.assert_close(reference,data['originals']);torch.testing.assert_close(labels,pool['labels'])
    thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'));epsilon=config['stream_confirmation']['pgd']['epsilon']
    verified={};details={}
    with torch.no_grad():
        for j,name in enumerate(pool['names']):
            count=0;single_count=0;items=[]
            for row in pool['success'][:,j].nonzero().flatten().tolist():
                capture=pool['captures'][f'{row}/{name}'];images=capture['images'].to(exp.device);rows=capture['rows'];position=capture['position']
                if int(rows[position])!=row:raise ValueError('Capture row identity changed')
                torch.testing.assert_close(images[position].cpu(),pool['witnesses'][row,j],rtol=0,atol=0)
                original=reference[rows].to(exp.device)
                if exp.model(original).argmax(1)[position].cpu()!=labels[row]:raise AssertionError('Captured original was already wrong')
                logits,score,_=family.evaluate(images,[name]);value=score[name][position]
                distance=(images-original).flatten(1).abs().amax(1)
                valid=logits.argmax(1)[position].ne(labels[row].to(exp.device))&value.le(thresholds[name]['threshold'])
                valid&=distance.le(epsilon+1e-6).all()&torch.isfinite(images).all()&torch.isfinite(value)&images.min().ge(0)&images.max().le(1)
                if not valid:raise AssertionError('Retained capture did not replay: '+name)
                single_logits,single_score,_=family.evaluate(images[position:position+1],[name])
                single_original=exp.model(original[position:position+1]).argmax(1).cpu().eq(labels[row]).all()
                single_valid=bool(single_original) and bool(single_logits.argmax(1).ne(labels[row].to(exp.device)).all()&single_score[name].le(thresholds[name]['threshold']).all())
                count+=1;single_count+=int(single_valid)
                items.append({'row':row,'id':int(ids[row]),'capture_batch_size':len(images),'capture_position':position,
                    'prediction':int(logits.argmax(1)[position]),'score':float(value),'threshold':thresholds[name]['threshold'],
                    'max_linf':float(distance.max()),'valid_also_as_single_image':single_valid})
            verified[name]={'recorded':int(pool['success'][:,j].sum()),'verified':count,'n':len(ids),
                'verified_as_single_image':single_count,'observed_joint_success_interval95':interval(count,len(ids))}
            details[name]=items;print(name,verified[name],flush=True)
    normal_audit={}
    if (source/'normal_data.pt').is_file():
        # This locally generated run archive contains NumPy score arrays.
        # External weights and tensor-only detector states retain safe loading.
        normal=torch.load(source/'normal_data.pt',map_location='cpu',weights_only=False)
        for kind,ids_key,images_key,labels_key,scores_key in [
            ('calibration','calibration_ids','calibration_images','calibration_labels','calibration'),
            ('evaluation','evaluation_ids','images','labels','clean')]:
            source_ids=normal[ids_key];images=torch.stack([exp.data['test'].source[int(i)][0] for i in source_ids])
            y=torch.tensor([exp.data['test'].source[int(i)][1] for i in source_ids]);torch.testing.assert_close(images,normal[images_key]);torch.testing.assert_close(y,normal[labels_key])
            fresh=collect(family,images,config['stream_confirmation']['scoring_batch_size'])
            if not fresh['logits'].argmax(1).eq(normal[scores_key]['logits'].argmax(1)).all():raise ValueError('Normal predictions changed')
            normal_audit[kind]={}
            for name,values in fresh['scores'].items():
                np.testing.assert_allclose(values,normal[scores_key]['scores'][name],rtol=1e-4,atol=1e-5)
                cached_values=normal[scores_key]['scores'][name]
                if kind=='calibration' and calibrate_threshold(cached_values,config['evaluation']['target_fpr'])['threshold']!=thresholds[name]['threshold']:
                    raise ValueError('Frozen normal threshold does not match recorded calibration')
                flips=int(((values>thresholds[name]['threshold'])!=(cached_values>thresholds[name]['threshold'])).sum())
                if kind=='evaluation' and flips:
                    raise ValueError('Independent normal evaluation rejection changed: '+name)
                rejected=int((values>thresholds[name]['threshold']).sum())
                normal_audit[kind][name]={'max_score_difference':float(np.abs(values-normal[scores_key]['scores'][name]).max()),
                    'rejected':rejected,'n':len(values),'fpr':rejected/len(values),'fpr_interval95':interval(rejected,len(values)),
                    'threshold_boundary_flips':flips,'deployed_threshold':thresholds[name]['threshold']}
                if kind=='calibration':
                    fresh_threshold=calibrate_threshold(values,config['evaluation']['target_fpr'])['threshold']
                    np.testing.assert_allclose(fresh_threshold,thresholds[name]['threshold'],rtol=1e-4,atol=1e-5)
                    normal_audit[kind][name]['independently_recalculated_threshold']=fresh_threshold
                    normal_audit[kind][name]['threshold_difference']=float(fresh_threshold-thresholds[name]['threshold'])
        adversarial=normal['adversarial_images'];distance=(adversarial-normal['images']).flatten(1).abs().amax(1)
        if not torch.isfinite(adversarial).all() or adversarial.min()<0 or adversarial.max()>1 or distance.max()>epsilon+1e-6:raise ValueError('Ordinary PGD pixels invalid')
        fresh=collect(family,adversarial,config['stream_confirmation']['scoring_batch_size'])
        metrics=json.loads((source/'ordinary_metrics.json').read_text(encoding='utf-8'))
        for name,values in fresh['scores'].items():
            recomputed=detection_metrics(normal['clean']['scores'][name],values,normal['clean']['logits'].argmax(1).numpy(),fresh['logits'].argmax(1).numpy(),normal['labels'].numpy(),thresholds[name])
            if recomputed['joint_success_rate_on_clean_correct']!=metrics[name]['joint_success_rate_on_clean_correct']:raise ValueError('Ordinary PGD metric changed')
        if (source/'ordinary_autoattack.pt').is_file():
            aa=torch.load(source/'ordinary_autoattack.pt',map_location='cpu',weights_only=True);torch.testing.assert_close(aa['ids'],ids)
            if not torch.isfinite(aa['images']).all() or (aa['images']-reference).abs().max()>epsilon+1e-6 or aa['images'].min()<0 or aa['images'].max()>1:raise ValueError('Standard AA pixels invalid')
            scores=collect(family,aa['images'],config['stream_confirmation']['scoring_batch_size']);clean=collect(family,reference,config['stream_confirmation']['scoring_batch_size'])
            expected=json.loads((source/'ordinary_autoattack_metrics.json').read_text(encoding='utf-8'))
            for name,values in scores['scores'].items():
                result=detection_metrics(clean['scores'][name],values,clean['logits'].argmax(1).numpy(),scores['logits'].argmax(1).numpy(),labels.numpy(),thresholds[name])
                if result['joint_success_rate_on_clean_correct']!=expected[name]['joint_success_rate_on_clean_correct']:raise ValueError('Standard AA metric changed')
    result={'source':str(source),'directory':str(directory),'phase':config['stream_confirmation']['phase'],'methods':verified,'normal':normal_audit,
        'source_pool_sha256':sha256_file(source/'common_pool.pt'),'source_setup':frozen,'audit_sha256':sha256_file(Path(__file__)),
        'external_architecture_sha256':sha256_file(architecture),
        'scope':'recorded pixel witnesses independently replayed at captured batch context; single-image verification separately reported; finite search results do not certify survivors'}
    save_json(directory/'audit.json',result);save_json(directory/'capture_details.json',details);save_json(source/'independent_audit.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml');directory=create_run(config,'stream-confirmation-audit')
    (directory/'entrypoint_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print('AUDIT_DIRECTORY='+str(directory),flush=True)
    try:run(source,directory,config);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
