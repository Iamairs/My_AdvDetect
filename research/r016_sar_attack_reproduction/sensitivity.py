"""Controlled exploratory variants; original paper adapters remain untouched."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from advdetect.attacks.standard.sar import sraw, tps_grid
from advdetect.attacks.standard.scattering import ASCMRenderer, smgaa_one
from advdetect.datasets.mstar import MstarImages, validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import create_run, finish_run, save_json, sha256_file, stable_hash, seed_everything
from advdetect.utils.config import load_config, project_root, resolve_path
from .study import SOURCE_PATHS, select_ids, case_metrics, summarize, sync, save_tensor


class ResponseGain(nn.Module):
    """Scale added response only; keep original parameter/peak constraints."""
    def __init__(self, base, gain):
        super().__init__()
        self.base, self.gain = base, float(gain)
        if not 0 < self.gain <= 1:
            raise ValueError('Exploratory response gain must be in (0,1]')

    @property
    def low(self): return self.base.low

    @property
    def high(self): return self.base.high

    def constrain(self, *args, **kwargs): return self.base.constrain(*args, **kwargs)

    def forward(self, theta): return self.base(theta)*self.gain


def coordinate_calibration(renderer):
    """Map parameter x/y to image row/column via rendered point peaks."""
    device = renderer.low.device
    values = torch.arange(21, 109, device=device, dtype=torch.float32).clamp(max=107)
    probes = torch.zeros(176, 1, 7, device=device)
    probes[:, :, 0] = 1
    probes[:, :, 1:3] = 64
    probes[:88, 0, 1] = values
    probes[88:, 0, 2] = values
    with torch.no_grad():
        indices = torch.cat([renderer(part).flatten(1).argmax(1) for part in probes.split(32)])
        rows, cols = indices[:88]//128, indices[88:]%128
        # Independent joint probes verify separability and the x=row convention.
        pairs = [(i, j) for i in (0, 19, 43, 65, 87) for j in (0, 19, 43, 65, 87)]
        joint = torch.zeros(len(pairs), 1, 7, device=device)
        joint[:, :, 0] = 1
        for k, (i, j) in enumerate(pairs): joint[k, 0, 1:3] = joint.new_tensor([min(i+21,107), min(j+21,107)])
        actual = renderer(joint).flatten(1).argmax(1)
        expected = torch.stack([rows[i]*128+cols[j] for i, j in pairs])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    return {'rows': rows.cpu(), 'cols': cols.cpu(), 'joint_probes_checked': len(pairs),
            'interpretation': 'point-response peak proxy; x indexes image row, y image column; not segmentation'}


def energy_pool(image, calibration, fraction):
    """Image-only initialization heuristic; NOT SARBake or a target/shadow mask."""
    if not 0 < fraction <= 1: raise ValueError('Invalid pool fraction')
    energy = F.avg_pool2d(image.square(), 5, stride=1, padding=2)[0, 0]
    rows, cols = calibration['rows'].to(image.device), calibration['cols'].to(image.device)
    scores = energy[rows[:, None], cols[None, :]]
    count = max(1, math.ceil(fraction*scores.numel()))
    chosen = torch.argsort(scores.flatten(), descending=True, stable=True)[:count]
    mask = torch.zeros_like(scores, dtype=torch.bool).flatten()
    mask[chosen] = True
    return mask.reshape(88, 88).cpu()


def variant_grid(height, width, displacement, query_mode):
    if query_mode == 'author': return tps_grid(height, width, displacement)
    if query_mode != 'pixel_centers': raise ValueError(query_mode)
    # Same TPS source, target and solve as the author. Only evaluation coordinates
    # change from endpoints to pixel centers for align_corners=False.
    mh, mw, _ = displacement.shape
    device, dtype = displacement.device, displacement.dtype
    yy, xx = torch.meshgrid(torch.linspace(-1+1/mh, 1-1/mh, mh, device=device, dtype=dtype),
                            torch.linspace(-1+1/mw, 1-1/mw, mw, device=device, dtype=dtype), indexing='ij')
    boundary = displacement.new_tensor([[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]])
    source = torch.cat([torch.stack([xx, yy], -1).reshape(-1, 2), boundary])[None]
    target = source+torch.cat([displacement.reshape(-1, 2), torch.zeros_like(boundary)])[None]
    def kernel(a, b):
        d = (a[:, :, None]-b[:, None]).square().sum(-1)
        return d*torch.log(d+1e-9)
    count = source.shape[1]
    p = displacement.new_ones(1, count, 3); p[:, :, 1:] = source
    system = displacement.new_zeros(1, count+3, count+3)
    system[:, :count, :count] = kernel(source, source)
    system[:, :count, count:] = p; system[:, count:, :count] = p.transpose(1,2)
    rhs = displacement.new_zeros(1, count+3, 2); rhs[:, :count] = target
    coeff = torch.linalg.solve(system, rhs)
    query = displacement.new_ones(1, height, width, 2)
    query[..., 0] = torch.linspace(-1+1/width, 1-1/width, width, dtype=dtype)
    query[..., 1] = torch.linspace(-1+1/height, 1-1/height, height, dtype=dtype)[:, None]
    query = query.reshape(1, height*width, 2)
    affine = displacement.new_ones(1, height*width, 3); affine[:, :, 1:] = query
    return (affine@coeff[:, -3:]+kernel(query, source)@coeff[:, :-3]).reshape(1, height, width, 2)


def sraw_variant(model, image, label, cfg):
    """Full gradient, fixed query convention, best successful iterate retained."""
    mode = cfg['query_mode']; mh, mw = cfg.get('mesh_height',3), cfg.get('mesh_width',3)
    radius = image.new_tensor([2/(mw-1), 2/(mh-1)]).expand(mh,mw,2).clone()
    radius *= cfg['edge_noise_scale']/10
    radius[mh//2, mw//2] = image.new_tensor([2/(mw-1),2/(mh-1)])*cfg['center_noise_scale']
    noise = (torch.randn_like(radius)*cfg.get('initial_std_scale', .05)*radius).clamp(-radius, radius)
    momentum = torch.zeros_like(noise); best = None; best_key = (-1, -float('inf'))
    history = []
    for iteration in range(cfg['steps']+1):
        noise = noise.detach().requires_grad_(True)
        grid = variant_grid(*image.shape[-2:], noise, mode)
        adv = F.grid_sample(image, grid, align_corners=False, padding_mode='zeros').clamp(0,1)
        logits = model(adv); loss = F.cross_entropy(logits, label)
        wrong = bool(logits.argmax(1).ne(label).item()); key = (int(wrong), float(loss.detach()))
        history.append({'iteration': iteration, 'wrong': wrong, 'loss': key[1]})
        if key > best_key:
            best_key = key; best = (adv.detach(), noise.detach().clone(), iteration)
        if iteration == cfg['steps']: break
        gradient = torch.autograd.grad(loss, noise)[0]
        if not torch.isfinite(gradient).all(): raise FloatingPointError('Invalid TPS gradient')
        momentum = cfg.get('decay',1.)*momentum+gradient/(gradient.abs().mean()+1e-8)
        noise = (noise.detach()+cfg['rho']*momentum).clamp(-radius,radius)
    value, displacement, best_iteration = best
    return value, {'displacement': displacement.cpu(), 'best_iteration': best_iteration, 'history': history,
                   'terminal_displacement': noise.detach().cpu(), 'terminal_wrong': wrong,
                   'query_mode': mode, 'selection': 'best_success_then_cross_entropy',
                   'control_point_radius': radius.cpu()}


def prepare(cfg, directory):
    torch.set_num_threads(cfg['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    root = resolve_path(cfg['dataset']['root']); model_path = resolve_path(cfg['model']['checkpoint'])
    payload = torch.load(model_path, map_location='cpu', weights_only=False)
    validate_classifier_dataset(payload, root)
    model = MstarResNet18(payload).to(cfg['device']).eval().requires_grad_(False)
    data = MstarImages(root/cfg['dataset']['split'])
    if cfg.get('cohort_run'):
        reference = resolve_path(cfg['cohort_run'])
        old = json.loads((reference/'binding.json').read_text(encoding='utf-8'))
        assert old['model_sha256'] == sha256_file(model_path)
        assert old['conversion_manifest_sha256'] == sha256_file(root/'conversion_manifest.json')
        clean = torch.load(reference/'clean.pt', map_location='cpu', weights_only=False)
        ids = clean['ids']
    else: ids = select_ids(data,cfg)
    entries, images, labels = [], [], []
    for identity in ids:
        image,label,_ = data[identity]; images.append(image); labels.append(label)
        path = Path(data.dataset.samples[identity][0])
        entries.append({'id':identity,'label':label,'path':path.relative_to(root).as_posix(),'png_sha256':sha256_file(path)})
    images,labels = torch.stack(images),torch.tensor(labels)
    with torch.no_grad(): logits = torch.cat([model(v.to(cfg['device'])).cpu() for v in images.split(16)])
    if cfg.get('cohort_run'):
        torch.testing.assert_close(images,clean['images'],atol=0,rtol=0)
        torch.testing.assert_close(labels,clean['labels'],atol=0,rtol=0)
        torch.testing.assert_close(logits.argmax(1),clean['logits'].argmax(1))
    paths = SOURCE_PATHS+['research/r016_sar_attack_reproduction/sensitivity.py',
                          'scripts/studies/sar_attacks/run_sensitivity.py']
    hashes = {p:sha256_file(project_root()/p) for p in paths}
    binding = {'config_sha256':stable_hash(cfg),'model_sha256':sha256_file(model_path),
               'conversion_manifest_sha256':sha256_file(root/'conversion_manifest.json'),
               'entries':entries,'classes':data.classes,'source_hashes':hashes,
               'selection':'ground_truth_balanced_before_predictions' if not cfg.get('cohort_run') else 'same_fixed_previous_cohort',
               'scope':cfg['scope']}
    digest = stable_hash(binding); binding['binding_sha256'] = digest
    path = directory/'binding.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != binding: raise ValueError('Changed binding')
    save_json(path,binding)
    for relative,digest_source in hashes.items():
        dest=directory/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha256_file(dest)!=digest_source: raise ValueError('Snapshot changed')
        dest.write_bytes((project_root()/relative).read_bytes())
    save_tensor(directory/'clean.pt',{'images':images,'labels':labels,'logits':logits,'ids':ids,'binding_sha256':digest})
    return model,images,labels,logits,ids,binding


def generate(cfg,directory):
    model,images,labels,clean_logits,ids,binding=prepare(cfg,directory)
    device=torch.device(cfg['device']); renderer=ASCMRenderer().to(device)
    calibration=coordinate_calibration(renderer)
    save_tensor(directory/'coordinate_calibration.pt',calibration)
    summary={}
    for method in cfg['methods']:
        name,kind=method['name'],method['kind']; rows=[]; values=[];details=[]
        for k,identity in enumerate(ids):
            path=directory/'cases'/name/f'{identity:05d}.pt'
            # Shared random seed across factor variants; names never change the seed.
            seed=int(cfg['seed'])+int(identity)+int(method.get('seed_offset',0))
            image=images[k:k+1].to(device); label=int(labels[k])
            if path.exists():
                case=torch.load(path,map_location='cpu',weights_only=False)
                if case['binding_sha256']!=binding['binding_sha256'] or case['method']!=method: raise ValueError('Stale cache')
            else:
                seed_everything(seed);sync(device);start=time.perf_counter()
                if kind=='smgaa':
                    mask=energy_pool(image,calibration,method['pool_fraction']) if method['pool']=='energy' else None
                    scaled=ResponseGain(renderer,method.get('gain',1.))
                    adv,info=smgaa_one(model,image,label,method,seed=seed,mask=mask,renderer=scaled)
                    info.update(pool_mask=mask,response_gain=method.get('gain',1.))
                elif kind=='sraw_variant': adv,info=sraw_variant(model,image,labels[k:k+1].to(device),method)
                elif kind=='sraw_original':
                    adv,maps=sraw(model,image,labels[k:k+1].to(device),method)
                    info={'displacement':maps[0].cpu(),'query_mode':'author'}
                elif kind=='control':
                    displacement=image.new_zeros(3,3,2)
                    with torch.no_grad(): adv=F.grid_sample(image,variant_grid(128,128,displacement,method['query_mode']),align_corners=False).clamp(0,1)
                    info={'displacement':displacement.cpu(),'query_mode':method['query_mode']}
                else: raise ValueError(kind)
                sync(device);elapsed=time.perf_counter()-start
                with torch.no_grad(): out=model(adv).cpu()[0]
                if not torch.isfinite(adv).all() or adv.min()<0 or adv.max()>1: raise ValueError('Invalid output')
                case={'image':adv.cpu(),'logits':out,'info':info,'seed':seed,'method':method,
                      'generation_seconds':elapsed,'binding_sha256':binding['binding_sha256']}
                save_tensor(path,case)
            row=case_metrics(images[k:k+1],case['image'],label,clean_logits[k],case['logits'])
            row.update(id=identity,label=label,**{'class':binding['classes'][label]},seed=seed,generation_seconds=case['generation_seconds'])
            if kind=='sraw_variant':
                row.update(best_iteration=case['info']['best_iteration'],terminal_wrong=case['info']['terminal_wrong'])
            if kind=='smgaa': row['iterations']=case['info']['iterations']
            rows.append(row);values.append(case['image']);details.append(case['info'])
            if (k+1)%10==0 or k==len(ids)-1:
                print(f'{name} {k+1}/{len(ids)} success={sum(r["attack_success"] for r in rows)}/{sum(r["clean_correct"] for r in rows)}',flush=True)
        metrics=summarize(rows)
        metrics.update(kind=kind,is_adversarial_attack=kind!='control')
        if kind=='sraw_variant': metrics['terminal_successes']=sum(r['clean_correct'] and r['terminal_wrong'] for r in rows)
        if kind=='smgaa': metrics['mean_iterations']=float(np.mean([r['iterations'] for r in rows]))
        summary[name]=metrics
        with (directory/f'{name}_per_sample.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        save_tensor(directory/f'{name}.pt',{'images':torch.cat(values),'labels':labels,'ids':ids,'method':method,
                    'details':details,'per_sample':rows,'binding_sha256':binding['binding_sha256'],
                    'input_scale':'[0,1]','attack_target':'classifier_only;not_detector_adaptive'})
        save_json(directory/'summary.json',summary)
    finish_run(directory,'complete',completed_methods=list(summary))
    print('RUN_COMPLETE='+str(directory),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--run-dir')
    args=p.parse_args();cfg=load_config(args.config)
    directory=resolve_path(args.run_dir) if args.run_dir else create_run(cfg,'sar-sensitivity')
    print('RUN_DIR='+str(directory),flush=True)
    try: generate(cfg,directory)
    except Exception as exc:
        finish_run(directory,'failed',error=repr(exc));raise
