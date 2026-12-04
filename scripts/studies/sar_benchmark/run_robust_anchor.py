"""Adversarially fine-tune a reference encoder; compare without changing primary."""
from __future__ import annotations
import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from advdetect.utils.artifacts import choose_device,create_run,finish_run,save_json,seed_everything,sha256_file,stable_hash
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import load_data,load_model,stack_data
from research.r015_sar_benchmark.robust_anchor import RobustAnchoredCSRD,RobustReferenceConfidence
from research.r015_sar_benchmark.experiment import (atomic_save,collect,prepare,score_and_calibrate,
    standard_evaluation,adaptive_evaluation,natural_evaluation,cost_evaluation)


def train_anchor(config,directory,data,device):
    path=directory/'robust_reference_encoder.pt'
    if path.is_file():
        return torch.load(path,map_location=device,weights_only=False)['model']
    import torchattacks
    cfg=config['robust_anchor']
    seed_everything(int(cfg['seed']))
    model,_=load_model(config,device)
    model.requires_grad_(True)
    optimizer=torch.optim.SGD(model.parameters(),lr=float(cfg['learning_rate']),momentum=cfg['momentum'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'])
    loader=DataLoader(data['fit'],batch_size=cfg['batch_size'],shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(cfg['seed']))
    dev_x,dev_y,dev_ids=stack_data(data['development'])
    best_robust=-1.;history=[];started=time.perf_counter()
    model.eval()
    clean_logits,_=collect(model,dev_x,device,detector=False)
    save_json(directory/'anchor_initial_development.json',{'clean_accuracy':float(clean_logits.argmax(1).eq(dev_y).float().mean()),
              'ids':dev_ids.tolist(),'checkpoint_policy':'max_development_robust_accuracy_subject_to_clean_accuracy_at_least_0.95'})
    for epoch in range(int(cfg['epochs'])):
        loss_sum=count=0
        attack=torchattacks.PGD(model,eps=cfg['epsilon'],alpha=cfg['attack_step_size'],steps=cfg['attack_steps'],random_start=True)
        for x,y,_ in loader:
            x,y=x.to(device),y.to(device)
            model.eval()
            adversarial=attack(x,y).detach()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            combined=model(torch.cat([x,adversarial]))
            clean,adv=combined.chunk(2)
            loss=(1-cfg['adversarial_fraction'])*F.cross_entropy(clean,y)+cfg['adversarial_fraction']*F.cross_entropy(adv,y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite robust reference training loss')
            loss.backward();optimizer.step()
            loss_sum+=float(loss)*len(x);count+=len(x)
        scheduler.step();model.eval()
        logits,_=collect(model,dev_x,device,detector=False)
        clean_accuracy=float(logits.argmax(1).eq(dev_y).float().mean())
        adversarial=[]
        attacker=torchattacks.PGD(model,eps=cfg['epsilon'],alpha=cfg['attack_step_size'],steps=cfg['development_attack_steps'],random_start=True)
        for start in range(0,len(dev_x),8):
            image=attacker(dev_x[start:start+8].to(device),dev_y[start:start+8].to(device)).detach()
            with torch.no_grad():
                adversarial.append(model(image).cpu())
        robust_accuracy=float(torch.cat(adversarial).argmax(1).eq(dev_y).float().mean())
        row={'epoch':epoch+1,'fit_loss':loss_sum/count,'development_clean_accuracy':clean_accuracy,
             'development_pgd20_robust_accuracy':robust_accuracy,'elapsed_seconds':time.perf_counter()-started}
        history.append(row)
        print('ANCHOR '+json.dumps(row),flush=True)
        if clean_accuracy>=cfg['minimum_development_clean_accuracy'] and robust_accuracy>best_robust:
            best_robust=robust_accuracy
            # A state_dict is portable and keeps optimizer/training graphs out.
            atomic_save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch+1,
                         'development':row},directory/'anchor_best_state.pt')
        save_json(directory/'anchor_training_history.json',history)
    if not (directory/'anchor_best_state.pt').is_file():
        raise RuntimeError('No robust reference epoch met the predeclared clean-accuracy constraint; no test-driven fallback')
    best=torch.load(directory/'anchor_best_state.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best['state_dict'])
    model.eval().requires_grad_(False)
    atomic_save({'model':model,'best_epoch':best['epoch'],'development':best['development'],
                 'training_config':cfg},path)
    return model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/experiments/studies/sar_benchmark/mstar_robust_anchor.yaml')
    parser.add_argument('--run-dir')
    args=parser.parse_args()
    cfg=load_config(args.config)
    directory=resolve_path(args.run_dir) if args.run_dir else create_run(cfg,'mstar-robust-reference')
    if args.run_dir and load_config(directory/'config.yaml')!=cfg:
        raise ValueError('Cannot alter a frozen run configuration')
    print('RUN_DIRECTORY='+str(directory),flush=True)
    seed_everything(cfg['seed']);torch.set_num_threads(cfg['cpu_threads']);device=choose_device(cfg['device'])
    try:
        implementation={relative:sha256_file(ROOT/relative) for relative in [
            'scripts/studies/sar_benchmark/run_robust_anchor.py',
            'research/r015_sar_benchmark/robust_anchor.py',
            'research/r015_sar_benchmark/experiment.py',
            'research/r015_sar_benchmark/core.py',
            'src/advdetect/optimization/simplex.py']}
        binding_path=directory/'training_implementation.json'
        if binding_path.is_file() and json.loads(binding_path.read_text(encoding='utf-8'))!=implementation:
            raise ValueError('Training/optimization implementation changed on resume')
        save_json(binding_path,implementation)
        data,sources,manifest,primary,metadata=prepare(cfg,directory,device)
        source=resolve_path(cfg['robust_anchor']['source_run'])
        if not (source/'standard_metrics.json').is_file():
            raise RuntimeError('Complete the frozen baseline standard evaluation before this optimization')
        baseline_binding={'directory':str(source),'frozen_detectors_sha256':sha256_file(source/'frozen_detectors.pt'),
                          'config_sha256':sha256_file(source/'config.yaml'),'classifier_sha256':metadata['sha256']}
        baseline_path=directory/'optimization_reference_source.json'
        if baseline_path.is_file() and json.loads(baseline_path.read_text(encoding='utf-8'))!=baseline_binding:
            raise ValueError('Baseline reference source changed on resume')
        save_json(baseline_path,baseline_binding)
        anchor=train_anchor(cfg,directory,data,device)
        primary.eval().requires_grad_(False)
        frozen_path=directory/'frozen_detectors.pt'
        if frozen_path.is_file():
            saved=torch.load(frozen_path,map_location=device,weights_only=False)
            if saved['config_sha256']!=stable_hash(cfg) or saved['classifier_sha256']!=metadata['sha256']:
                raise ValueError('Robust candidate checkpoint binding changed')
            methods=saved['methods'];primary=methods['CSRD'].model
        else:
            saved=torch.load(source/'frozen_detectors.pt',map_location=device,weights_only=False)
            original=saved['methods']['CSRD']
            primary=original.model
            selected=RobustAnchoredCSRD(primary,anchor,copy.deepcopy(cfg['shared']),device)
            selected.fit(data['fit'],cfg)
            methods={'CSRD':original,'RA_Confidence':RobustReferenceConfidence(primary,anchor),'CSRD_RA':selected}
            for detector in methods.values():
                detector.eval().requires_grad_(False)
            atomic_save({'methods':methods,'classifier_sha256':metadata['sha256'],'config_sha256':stable_hash(cfg),
                         'anchor_checkpoint_sha256':sha256_file(directory/'robust_reference_encoder.pt')},frozen_path)
        del saved
        for path in (source/'attacks').glob('*.pt'):
            destination=directory/'attacks'/path.name
            destination.parent.mkdir(exist_ok=True)
            if not destination.is_file():
                shutil.copyfile(path,destination)
        normal,thresholds=score_and_calibrate(cfg,directory,methods,data,device)
        standard_evaluation(cfg,directory,methods,data,device,primary,metadata,normal,thresholds)
        adaptive_evaluation(cfg,directory,methods,data,device,normal,thresholds)
        natural_evaluation(cfg,directory,methods,data,sources,device,thresholds)
        cost_evaluation(cfg,directory,methods,data,device,primary)
        from research.r015_sar_benchmark.reporting import report_robust
        report_robust(cfg,directory,methods,data,device)
        finish_run(directory,'complete')
        print('ROBUST_REFERENCE_COMPLETE='+str(directory),flush=True)
    except BaseException as error:
        finish_run(directory,'failed',error=repr(error));raise


if __name__=='__main__':
    main()
