"""从冻结状态独立重放R007各方法的真实绕过，不生成攻击。"""
from pathlib import Path
import argparse
import json
import sys
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import create_run,finish_run,save_json,sha256_file
from advdetect.experiments.workflow import Experiment
from research.r007_saliency_evidence import SaliencyEvidenceDetector
from research.r007_saliency_evidence.legacy_lr import load_verified_legacy_lr
from scripts.studies.saliency_evidence.run_saliency_evidence import Family


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();source=resolve_path(args.run_dir);config=load_config(source/'config.yaml')
    directory=create_run(config,'saliency-evidence-audit')
    try:
        experiment=Experiment(config,directory)
        saved=torch.load(source/'saliency_state.pt',map_location='cpu',weights_only=True)
        if saved['binding']!=experiment.binding:raise ValueError('Source model/data/split binding mismatch')
        for name,digest in saved['source_hashes'].items():
            if sha256_file(ROOT/name)!=digest:raise ValueError('Saliency source changed: '+name)
        lr=load_verified_legacy_lr(experiment,config,source)
        method=SaliencyEvidenceDetector(experiment.model,config['saliency_evidence']).to(experiment.device)
        method.restore(saved['state']);family=Family(experiment.model,method,lr)
        pool=torch.load(source/'common_pool.pt',map_location='cpu',weights_only=True)
        thresholds=json.loads((source/'calibration.json').read_text(encoding='utf-8'))
        if pool['names']!=family.names:raise ValueError('Variant order differs')
        original=torch.stack([experiment.data['test'].source[int(i)][0] for i in pool['ids']])
        torch.testing.assert_close(original,pool['originals'])
        verified={}
        with torch.no_grad():
            if not experiment.model(original.to(experiment.device)).argmax(1).cpu().eq(pool['labels']).all():raise AssertionError('Original not correct')
            for j,name in enumerate(pool['names']):
                x=pool['witnesses'][:,j].to(experiment.device)
                logits,score,_=family.evaluate(x,[name]);values=score[name]
                linf=(x-original.to(x.device)).flatten(1).abs().amax(1)
                good=logits.argmax(1).ne(pool['labels'].to(x.device))&values.le(thresholds[name]['threshold'])
                good&=linf.le(config['saliency_study']['joint_attack']['epsilon']+1e-6)&torch.isfinite(x.flatten(1)).all(1)&torch.isfinite(values)
                good&=x.flatten(1).amin(1).ge(0)&x.flatten(1).amax(1).le(1)
                recorded=pool['success'][:,j].to(x.device)
                if (recorded&~good).any():raise AssertionError('Invalid witness: '+name)
                verified[name]={'verified':int((recorded&good).sum()),'recorded':int(recorded.sum()),'n':len(x),'max_linf':float(linf.max())}
                print(name,verified[name],flush=True)
        result={'source':str(source),'audit':str(directory),'source_weights_and_identity_verified':True,'methods':verified,
                'pool_sha256':sha256_file(source/'common_pool.pt')}
        save_json(directory/'audit.json',result);save_json(source/'independent_audit.json',result)
        finish_run(directory,'complete')
    except BaseException as exc:
        finish_run(directory,'failed',error=str(exc));raise


if __name__=='__main__':main()
