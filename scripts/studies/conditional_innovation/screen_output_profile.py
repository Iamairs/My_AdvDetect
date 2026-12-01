"""缓存预筛正常输出模式与参照的组合；只作开发否证，不宣称自适应确认。"""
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
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r010_conditional_innovation.heteroscedastic import HeteroscedasticInnovation
from research.r010_conditional_innovation.output_profile import NormalOutputProfile


def run(config,directory,audit):
    torch.set_num_threads(2)
    source=resolve_path('outputs/conditional_innovation/20261030_201458_conditional-noise-cache-screen_2b7f0c')
    saved=torch.load(source/'innovation_state.pt',map_location='cpu',weights_only=True);state=saved['state']
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Conditional source changed')
    cached=torch.load(resolve_path(saved['source_support_run'])/'feature_cache.pt',map_location='cpu',weights_only=True)
    model=HeteroscedasticInnovation(classes=10,dimension=512,feature_module=state['feature_module'],ridge=state['ridge'],shrinkage=state['shrinkage'],
        variance_hidden=state['variance_hidden'],log_variance_bound=state['log_variance_bound']);model.restore(state)
    profile=NormalOutputProfile();profile.fit(cached['fit']['logits'])
    def components(data):
        with torch.no_grad():
            raw=model.raw_from_cache(*[data[n] for n in ['logits','auxiliary','features']])
            return torch.stack([raw[:,1],profile.score(data['logits']),raw[:,7]],1)
    fitted=components(cached['fit']);mean=fitted.mean(0);std=fitted.std(0,unbiased=False).clamp_min(1e-4)
    def scores(data):
        raw=components(data);z=(raw-mean)/std
        return {'predicted_margin':raw[:,0].numpy(),'weak_output_profile':raw[:,1].numpy(),
            'reference_profile_max':z[:,:2].amax(1).numpy(),'reference_profile_noise_max':z.amax(1).numpy()}
    values={n:scores(cached[n]) for n in ['calibration','clean','adversarial']}
    thresholds={n:calibrate_threshold(v,config['evaluation']['target_fpr']) for n,v in values['calibration'].items()}
    cp=cached['clean']['logits'].argmax(1).numpy();ap=cached['adversarial']['logits'].argmax(1).numpy();labels=cached['clean']['labels'].numpy()
    metrics={n:detection_metrics(values['clean'][n],values['adversarial'][n],cp,ap,labels,thresholds[n]) for n in thresholds}
    features=torch.load(audit/'witness_features.pt',map_location='cpu',weights_only=True)
    if features['binding']!=saved['binding'] or features['anchor_sha256']!=saved['anchor_sha256']:raise ValueError('Witness encoder identities differ')
    success={n:np.zeros(len(features['ids']),dtype=bool) for n in thresholds}
    for prior,data in features['methods'].items():
        proposed=scores(data);wrong=data['logits'].argmax(1).ne(features['labels']).numpy()
        for n,v in proposed.items():success[n]|=wrong&(v<=thresholds[n]['threshold'])
    save_json(directory/'ordinary_metrics.json',metrics);save_json(directory/'retained_witness_screen.json',{'n':len(features['ids']),
        'accepted_wrong_counts':{n:int(v.sum()) for n,v in success.items()},'source_audit':str(audit),
        'scope':'CPU heads on already verified retained encoder features only; no own adaptive attacks or pixel replay for these new combinations'})
    torch.save({'profile':profile.state_dict(),'mean':mean,'std':std,'innovation_source':str(source),
        'encoder_binding':saved['binding'],'source_witness_features_sha256':sha256_file(audit/'witness_features.pt')},directory/'profile_state.pt')
    for n,v in metrics.items():print(n,'ordinary',v['joint_success_rate_on_clean_correct'],'FPR',v['clean_fpr'],'retained',int(success[n].sum()),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--audit-run',default='outputs/conditional_innovation/20261030_202238_innovation-audit-geometry_279055')
    args=parser.parse_args();config=load_config('configs/experiments/studies/conditional_innovation/cifar10_heteroscedastic.yaml')
    directory=create_run(config,'output-profile-cache-screen');print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory,resolve_path(args.audit_run));finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
