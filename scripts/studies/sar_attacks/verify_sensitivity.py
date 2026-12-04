"""Independent replay using original author renderers and changed TPS query."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import argparse
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from skimage.metrics import structural_similarity
from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
from advdetect.models.mstar import MstarResNet18
from advdetect.utils.artifacts import save_json,sha256_file
from advdetect.utils.config import load_config,resolve_path
from research.r016_sar_attack_reproduction.oracles import smgaa_author,sraw_author


def verify(run):
    cfg=load_config(run/'config.yaml')
    binding=json.loads((run/'binding.json').read_text(encoding='utf-8'))
    metadata=json.loads((run/'metadata.json').read_text(encoding='utf-8'))
    assert metadata['status']=='complete'
    for p,d in binding['source_hashes'].items():
        assert sha256_file(ROOT/p)==sha256_file(run/'source_snapshot'/p)==d,p
    device=torch.device(cfg['device']);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    modelpath=resolve_path(cfg['model']['checkpoint']);root=resolve_path(cfg['dataset']['root'])
    assert sha256_file(modelpath)==binding['model_sha256']
    assert sha256_file(root/'conversion_manifest.json')==binding['conversion_manifest_sha256']
    payload=torch.load(modelpath,map_location='cpu',weights_only=False);validate_classifier_dataset(payload,root)
    model=MstarResNet18(payload).to(device).eval().requires_grad_(False)
    data=MstarImages(root/cfg['dataset']['split'])
    clean=torch.load(run/'clean.pt',map_location='cpu',weights_only=False)
    assert clean['binding_sha256']==binding['binding_sha256']
    for k,e in enumerate(binding['entries']):
        image,label,identity=data[e['id']]
        assert e['png_sha256']==sha256_file(root/e['path']) and identity==clean['ids'][k]
        assert label==e['label']==int(clean['labels'][k])
        torch.testing.assert_close(image,clean['images'][k],atol=0,rtol=0)
    with torch.no_grad():cl=torch.cat([model(x[None].to(device)).cpu() for x in clean['images']])
    torch.testing.assert_close(cl.argmax(1),clean['logits'].argmax(1))
    correct=cl.argmax(1).eq(clean['labels'])
    asc=smgaa_author();tps=sraw_author()
    calibration=torch.load(run/'coordinate_calibration.pt',map_location='cpu',weights_only=False)
    probes=torch.zeros(176,1,7,device=device);probes[:,:,0]=1;probes[:,:,1:3]=64
    v=torch.arange(21,109,device=device).clamp(max=107)
    probes[:88,0,1]=v;probes[88:,0,2]=v
    with torch.no_grad():indices=torch.cat([asc['ASCimaging'](p).flatten(1).argmax(1).cpu() for p in probes.split(32)])
    torch.testing.assert_close(calibration['rows'],indices[:88]//128,atol=0,rtol=0)
    torch.testing.assert_close(calibration['cols'],indices[88:]%128,atol=0,rtol=0)
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'));results={}
    for method in cfg['methods']:
        name,kind=method['name'],method['kind']
        cache=torch.load(run/f'{name}.pt',map_location='cpu',weights_only=False)
        assert cache['binding_sha256']==binding['binding_sha256'] and cache['ids']==clean['ids'] and cache['method']==method
        torch.testing.assert_close(cache['labels'],clean['labels'],atol=0,rtol=0)
        predictions=[];errors=[];ssim=[];psnr=[];terminal_count=0
        for k,identity in enumerate(clean['ids']):
            case=torch.load(run/'cases'/name/f'{identity:05d}.pt',map_location='cpu',weights_only=False)
            assert case['seed']==cfg['seed']+identity+method.get('seed_offset',0)
            assert case['binding_sha256']==binding['binding_sha256'] and case['method']==method
            image=clean['images'][k:k+1].to(device);actual=cache['images'][k:k+1]
            torch.testing.assert_close(actual,case['image'],atol=0,rtol=0)
            assert actual.dtype==torch.float32 and torch.isfinite(actual).all() and actual.min()>=0 and actual.max()<=1
            info=case['info']
            with torch.no_grad():
                if kind=='smgaa':
                    theta=info['theta'].to(device)
                    assert (theta>=asc['EPS_min']).all() and (theta<=asc['EPS_max']).all()
                    types=torch.tensor(asc['PFset'][info['scatterer_type_indices'],3],device=device)
                    torch.testing.assert_close(theta[0,:,3].double(),types.double(),atol=0,rtol=0)
                    rebuilt=(image+asc['ASCimaging'](theta)*method['gain']).clamp(0,1)
                    assert info['response_gain']==method['gain']
                    if method['pool']=='energy':
                        mask=info['pool_mask'];assert mask.shape==(88,88) and int(mask.sum())==math.ceil(method['pool_fraction']*88*88)
                        energy=F.avg_pool2d(image.square(),5,stride=1,padding=2)[0,0].cpu()
                        scores=energy[calibration['rows'][:,None],calibration['cols'][None,:]]
                        assert float(scores[mask].min())>=float(scores[~mask].max())-1e-7
                    else: assert info['pool_mask'] is None
                else:
                    kwargs={'device':device}
                    if kind!='control': kwargs.update(center_noise_scale=method['center_noise_scale'],edge_noise_scale=method['edge_noise_scale'])
                    obj=tps['SRAWAttack'](model,**kwargs)
                    d=info['displacement'].to(device)
                    if kind!='control':torch.testing.assert_close(obj.clamp_map(d),d,atol=1e-7,rtol=0)
                    engine=tps['TPS']((128,128),device=device)
                    if info['query_mode']=='pixel_centers':
                        q=torch.linspace(-1+1/128,1-1/128,128);yy,xx=torch.meshgrid(q,q,indexing='ij')
                        engine.grid[...,0]=xx.flatten();engine.grid[...,1]=yy.flatten()
                    grid=engine(obj.grid_points_src()[None],obj.grid_points_trg(d)[None])
                    rebuilt=F.grid_sample(image,grid,align_corners=False,padding_mode='zeros').clamp(0,1)
                    if kind=='sraw_variant':
                        history=info['history'];assert len(history)==method['steps']+1
                        best=max(history,key=lambda h:(int(h['wrong']),h['loss']))
                        assert best['iteration']==info['best_iteration']
                        terminal=info['terminal_displacement'].to(device)
                        torch.testing.assert_close(obj.clamp_map(terminal),terminal,atol=1e-7,rtol=0)
                        tg=engine(obj.grid_points_src()[None],obj.grid_points_trg(terminal)[None])
                        terminal_wrong=bool(model(F.grid_sample(image,tg,align_corners=False).clamp(0,1)).argmax(1).ne(clean['labels'][k].to(device)))
                        assert terminal_wrong==info['terminal_wrong']
                        terminal_count+=bool(correct[k]) and terminal_wrong
                err=float((rebuilt.cpu()-actual).abs().max());errors.append(err)
                torch.testing.assert_close(rebuilt.cpu(),actual,atol=1e-5,rtol=2e-5)
                pred=int(model(actual.to(device)).argmax());predictions.append(pred)
                assert pred==int(case['logits'].argmax())==cache['per_sample'][k]['adversarial_prediction']
                assert bool(correct[k] and pred!=int(clean['labels'][k]))==cache['per_sample'][k]['attack_success']
                if kind=='sraw_variant' and any(h['wrong'] for h in info['history']):assert pred!=int(clean['labels'][k])
            mse=float((actual-clean['images'][k:k+1]).square().mean())
            if mse>0:psnr.append(float(-10*np.log10(mse)))
            ssim.append(float(structural_similarity(actual.squeeze().numpy(),clean['images'][k].squeeze().numpy(),data_range=1)))
        successful=int((correct & torch.tensor(predictions).ne(clean['labels'])).sum())
        assert successful==summary[name]['successful_attacks']
        assert int(correct.sum())==summary[name]['clean_correct']
        assert abs(float(np.mean(ssim))-summary[name]['ssim_mean'])<1e-6
        assert abs(float(np.mean(psnr))-summary[name]['psnr_mean_finite_db'])<1e-6
        if kind=='sraw_variant':assert terminal_count==summary[name]['terminal_successes']
        results[name]={'samples':len(predictions),'successful_attacks_or_control_errors':successful,
                       'max_author_reconstruction_error':max(errors),'file_sha256':sha256_file(run/f'{name}.pt')}
        print('VERIFIED '+name+' '+str(results[name]),flush=True)
    if cfg.get('cohort_run'):
        reference=resolve_path(cfg['cohort_run']);old=torch.load(reference/'clean.pt',map_location='cpu',weights_only=False)
        assert old['ids']==clean['ids'];torch.testing.assert_close(old['images'],clean['images'],atol=0,rtol=0)
        oldcfg=load_config(reference/'config.yaml')
        if oldcfg['dataset'].get('partition'):
            partition=json.loads(resolve_path(oldcfg['dataset']['partition']).read_text(encoding='utf-8'))
            assert not set(clean['ids']) & set(partition['calibration_ids'])
    result={'status':'passed','outputs_checked':sum(r['samples'] for r in results.values()),'methods':results,
            'coordinate_mapping_verified_against_author':True,'current_and_execution_source_hashes_checked':True,
            'verification_script_sha256':sha256_file(Path(__file__))}
    save_json(run/'independent_verification.json',result)
    print('VERIFICATION_COMPLETE='+str(run),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    verify(resolve_path(parser.parse_args().run_dir))


if __name__ == '__main__':
    main()
