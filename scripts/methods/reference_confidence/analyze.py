"""对独立确认保留的成功见证解释参照迁移、软接受区和输出幅度。"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from advdetect.utils.config import load_config, resolve_path
from advdetect.utils.artifacts import choose_device, sha256_file, save_json
from scripts.methods.reference_confidence.export import load_export


def analyze_confirmed(source):
    source = resolve_path(source)
    if json.loads((source/'metadata.json').read_text(encoding='utf-8'))['status'] != 'complete':
        raise ValueError('Confirmation incomplete')
    audit=json.loads((source/'independent_audit.json').read_text(encoding='utf-8'))
    if audit['phase'] not in ('independent_confirmation64','matched_lr_sensitivity64') or sha256_file(source/'common_pool.pt')!=audit['source_pool_sha256']:
        raise ValueError('Missing or stale independent audit')
    config=load_config(source/'config.yaml')
    export_source=source if (source/'deployment_parity.json').is_file() else resolve_path(config['matched_lr_sensitivity']['source_run'])
    exported=json.loads((export_source/'deployment_parity.json').read_text(encoding='utf-8'))
    if sha256_file(resolve_path(exported['checkpoint']))!=exported['checkpoint_sha256']:
        raise ValueError('Exported checkpoint changed')
    device=choose_device(config['device'])
    detector,threshold,_=load_export(exported['checkpoint'],device)
    pool=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=False)
    mode='simple_confidence_max';column=pool['names'].index(mode);success=pool['success'][:,column].numpy()
    def details(images):
        captured=[]
        handle=detector.reference.register_forward_hook(lambda _module,_args,output:captured.append(output))
        try:value=detector.details(images.to(device))
        finally:handle.remove()
        if len(captured)!=1:raise ValueError('Expected one original reference output')
        return {**{name:tensor.cpu() for name,tensor in value.items()},'original_reference_logits':captured[0].cpu()}
    original={};rows=[]
    with torch.no_grad():
        for begin in range(0,len(pool['ids']),16):
            value=details(pool['originals'][begin:begin+16])
            for local in range(len(value['score'])):original[begin+local]={name:array[local] for name,array in value.items()}
        for row in np.flatnonzero(success):
            capture=pool['captures'][f'{row}/{mode}'];position=capture['position'];value=details(capture['images'])
            prediction=int(value['logits'][position].argmax());truth=int(pool['labels'][row]);score=float(value['score'][position])
            if prediction==truth or score>threshold:raise ValueError('Analyzed witness no longer satisfies deployed attack success')
            g=int(value['reference_logits'][position].argmax());g0=int(original[row]['reference_logits'].argmax())
            auxiliary=int(value['original_reference_logits'][position].argmax())
            if g!=prediction:category='accepted_disagreement'
            elif g0==truth:category='reference_head_migrated_from_correct'
            else:category='reference_head_was_already_incorrect_and_now_agrees'
            standardized=(value['components'][position]-detector.component_mean.cpu())/detector.component_std.cpu()
            rows.append({'row':int(row),'id':int(pool['ids'][row]),'truth':truth,'weak_adversarial_prediction':prediction,
                'reference_head_original_prediction':g0,'reference_head_adversarial_prediction':g,
                'original_reference_adversarial_prediction':auxiliary,'category':category,
                'reference_head_still_correct':g==truth,'original_reference_still_correct':auxiliary==truth,
                'head_prediction_unchanged':g==g0,'score':score,'threshold':threshold,
                'negative_reference_class_margin':float(value['components'][position,0]),
                'weak_logit_norm':float(value['components'][position,1]),
                'weak_logit_norm_original':float(original[row]['components'][1]),
                'standardized_components':standardized.tolist()})
    def median(values):return float(np.median(values)) if len(values) else None
    original_margin=np.array([-float(original[row]['components'][0]) for row in range(len(success))])
    caps=(detector.component_mean.cpu()+threshold*detector.component_std.cpu()).tolist()
    result={'source':str(source),'n':len(success),'retained_successes_analyzed':len(rows),
        'reference_head_still_correct':sum(v['reference_head_still_correct'] for v in rows),
        'original_reference_still_correct':sum(v['original_reference_still_correct'] for v in rows),
        'reference_head_prediction_unchanged':sum(v['head_prediction_unchanged'] for v in rows),
        'categories':{name:sum(v['category']==name for v in rows) for name in (
            'accepted_disagreement','reference_head_migrated_from_correct','reference_head_was_already_incorrect_and_now_agrees')},
        'deployed_component_upper_bounds':{'negative_reference_class_margin':caps[0],'weak_logit_norm':caps[1]},
        'weak_logit_norm_median_on_retained_successes':median([v['weak_logit_norm'] for v in rows]),
        'weak_logit_norm_original_median_for_same_images':median([v['weak_logit_norm_original'] for v in rows]),
        'original_reference_head_margin_medians':{'found':median(original_margin[success]),'not_found':median(original_margin[~success])},
        'rows':rows,'checkpoint_sha256':exported['checkpoint_sha256'],
        'scope':'Retained first accepted pixel witnesses, not full trajectories or all reachable adversarial states. Associations with original margins do not certify the unbroken inputs.'}
    save_json(source/'witness_mechanism_analysis.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    value=analyze_confirmed(parser.parse_args().run_dir)
    print(json.dumps({key:item for key,item in value.items() if key!='rows'},ensure_ascii=False))


if __name__=='__main__':main()
