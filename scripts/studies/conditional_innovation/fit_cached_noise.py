"""四折正常交叉拟合误差训练有界异方差头；不更新条件均值或任何骨干。"""
from pathlib import Path
import argparse
import json
import sys
from copy import deepcopy
import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.evaluation.metrics import calibrate_threshold,detection_metrics
from research.r010_conditional_innovation import ConditionalLogitInnovation
from research.r010_conditional_innovation.heteroscedastic import HeteroscedasticInnovation


def run(config,directory):
    torch.set_num_threads(2);cfg=config['conditional_noise'];torch.manual_seed(cfg['seed'])
    base=resolve_path(cfg['source_innovation_run']);saved=torch.load(base/'innovation_state.pt',map_location='cpu',weights_only=True)
    for name,digest in saved['source_hashes'].items():
        if sha256_file(ROOT/name)!=digest:raise ValueError('Base innovation changed: '+name)
    support=resolve_path(saved['source_support_run']);cached=torch.load(support/'feature_cache.pt',map_location='cpu',weights_only=True)
    if sha256_file(support/'feature_cache.pt')!=saved['source_cache_sha256']:raise ValueError('Frozen normal feature cache changed')
    state=saved['state'];model=HeteroscedasticInnovation(classes=state['classes'],dimension=state['dimension'],feature_module=state['feature_module'],
        ridge=state['ridge'],shrinkage=state['shrinkage'],variance_hidden=cfg['hidden'],log_variance_bound=cfg['log_variance_bound'])
    ConditionalLogitInnovation.restore(model,state);model.configure_noise()
    x=cached['fit']['features'];y=cached['fit']['logits'];count=len(x);folds=int(cfg['crossfit_folds'])
    if folds<2 or not 0<cfg['training_fraction']<1:raise ValueError('Need valid crossfit and normal selection split')
    perm=torch.randperm(count);out_of_fold=torch.empty_like(y)
    design=((x-model.feature_mean)/model.feature_std).double();targets=y.double()
    for fold in range(folds):
        selected=perm[fold::folds];mask=torch.ones(count,dtype=torch.bool);mask[selected]=False
        train=design[mask];target=targets[mask];xm=train.mean(0);ym=target.mean(0);centered=train-xm
        coefficient=torch.linalg.solve(centered.T@centered+model.ridge*len(train)*torch.eye(model.dimension,dtype=torch.double),centered.T@(target-ym))
        out_of_fold[selected]=((design[selected]-xm)@coefficient+ym).float()
        print('Normal residual crossfit',fold+1,folds,flush=True)
    residual=y-out_of_fold-model.residual_mean
    order=torch.randperm(count);cut=int(count*cfg['training_fraction']);fit=order[:cut];selection=order[cut:]
    optimizer=torch.optim.Adam(model.variance_head.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    model.variance_head.requires_grad_(True)
    def loss(indices):
        log_scale=model.log_scale(x[indices]);sigma=model.base_variance.sqrt()*torch.exp(.5*log_scale)
        normalized=residual[indices]/sigma
        quadratic=((normalized@model.correlation_precision)*normalized).sum(1)
        logdet=model.base_variance.log().sum()+log_scale.sum(1)+model.correlation_logdet
        return .5*(quadratic+logdet).mean()/model.classes
    with torch.no_grad():initial=float(loss(selection))
    best=initial;best_state=deepcopy(model.variance_head.state_dict());best_epoch=0;history=[]
    for epoch in range(cfg['epochs']):
        model.variance_head.train();shuffled=fit[torch.randperm(len(fit))]
        for begin in range(0,len(fit),cfg['batch_size']):
            indices=shuffled[begin:begin+cfg['batch_size']];optimizer.zero_grad();value=loss(indices)
            if not torch.isfinite(value):raise RuntimeError('Non-finite conditional-noise loss')
            value.backward();optimizer.step()
        model.variance_head.eval()
        with torch.no_grad():validation=float(loss(selection));training=float(loss(fit))
        history.append({'epoch':epoch+1,'fit_nll':training,'selection_nll':validation})
        if validation<best:best=validation;best_state=deepcopy(model.variance_head.state_dict());best_epoch=epoch+1
        if epoch%20==0:print('Noise epoch',epoch+1,'normal selection NLL',validation,flush=True)
    model.variance_head.load_state_dict(best_state);model.variance_head.eval().requires_grad_(False)
    arrays={};scores={};old=np.load(base/'scores.npz')
    with torch.no_grad():
        for stage in ['calibration','clean','adversarial']:
            data=cached[stage];raw=model.raw_from_cache(*[data[n] for n in ['logits','auxiliary','features']])
            scores[stage]={n:model.score_from_raw(raw,n).numpy() for n in model.modes};scores[stage]['lr']=old[f'{stage}__lr']
            for n,v in scores[stage].items():arrays[f'{stage}__{n}']=v
            for n in ConditionalLogitInnovation.modes:np.testing.assert_array_equal(scores[stage][n],old[f'{stage}__{n}'])
    thresholds={n:calibrate_threshold(v,config['evaluation']['target_fpr']) for n,v in scores['calibration'].items()}
    cp=cached['clean']['logits'].argmax(1).numpy();ap=cached['adversarial']['logits'].argmax(1).numpy();labels=cached['clean']['labels'].numpy()
    metrics={n:detection_metrics(scores['clean'][n],scores['adversarial'][n],cp,ap,labels,thresholds[n]) for n in thresholds}
    arrays.update(indices=cached['clean']['ids'].numpy(),labels=labels,clean_predictions=cp,adv_predictions=ap)
    np.savez_compressed(directory/'scores.npz',**arrays);save_json(directory/'ordinary_metrics.json',metrics);save_json(directory/'calibration.json',thresholds)
    with torch.no_grad():bound=model.fixed_reference_geometry(cached['clean']['features'],cached['clean']['labels'])
    correct=torch.tensor(cp==labels);geometry={n:{'fixed_reference_wrong_output_overlap_fraction':float(values[correct].le(thresholds[n]['threshold']).float().mean()),
        'boundary_quantiles':torch.quantile(values[correct].double(),torch.tensor([.05,.5,.95],dtype=torch.double)).tolist(),
        'threshold':thresholds[n]['threshold']} for n,values in bound.items()}
    save_json(directory/'output_geometry.json',{'methods':geometry,'scope':'fixed-reference output space only, no pixel-space guarantee'})
    save_json(directory/'noise_training.json',{'initial_selection_nll':initial,'selected_nll':best,'selected_epoch':best_epoch,'history':history,
        'crossfit_folds':folds,'fold_validation_rows':[perm[f::folds].tolist() for f in range(folds)],
        'variance_fit_rows':fit.tolist(),'variance_selection_rows':selection.tolist(),
        'scope':'normal training only; variance targets use held-out-fold mean predictions; deployment mean exactly unchanged'})
    torch.save({'state':model.state(),'binding':saved['binding'],'anchor_sha256':saved['anchor_sha256'],'source_support_run':str(support),
        'source_cache_sha256':saved['source_cache_sha256'],'source_state_sha256':saved['source_state_sha256'],
        'base_innovation_run':str(base),'base_innovation_state_sha256':sha256_file(base/'innovation_state.pt'),
        'source_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'research/r010_conditional_innovation/detector.py',
            ROOT/'research/r010_conditional_innovation/heteroscedastic.py']}},directory/'innovation_state.pt')
    save_json(directory/'scope.json',{'phase':'CPU cached conditional-noise pre-screen','adaptive_complete':False,'input_forward_audit_complete':False})
    print('NOISE_SELECTION',initial,best,best_epoch,flush=True)
    for n in model.extra_modes:print(n,{k:metrics[n][k] for k in ['clean_fpr','joint_success_rate_on_clean_correct']},geometry.get(n),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/experiments/studies/conditional_innovation/cifar10_heteroscedastic.yaml')
    args=parser.parse_args();config=load_config(args.config);directory=create_run(config,'conditional-noise-cache-screen');print('RUN_DIRECTORY='+str(directory),flush=True)
    try:run(config,directory);finish_run(directory,'complete')
    except BaseException as exc:finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
