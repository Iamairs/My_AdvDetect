"""下载指定RobustBench官方注册权重，校验结构并记录来源/哈希。"""
from pathlib import Path
import argparse
import importlib.metadata
import inspect
import json
import sys
from html.parser import HTMLParser
from urllib.parse import urlparse

import requests
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.config import load_config,resolve_path
from advdetect.utils.artifacts import sha256_file,save_json


class DriveForm(HTMLParser):
    def __init__(self):
        super().__init__();self.action=None;self.fields={};self.active=False
    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if tag=='form' and values.get('id')=='download-form':
            self.action=values.get('action');self.active=True
        if tag=='input' and self.active and values.get('name'):
            self.fields[values['name']]=values.get('value','')
    def handle_endtag(self,tag):
        if tag=='form':self.active=False


def load_anchor(config):
    from robustbench.model_zoo import model_dicts
    from robustbench.model_zoo.enums import BenchmarkDataset,ThreatModel
    cfg=config['anchor']
    entry=model_dicts[BenchmarkDataset(cfg['dataset'])][ThreatModel(cfg['threat_model'])][cfg['name']]
    if entry['gdrive_id']!=cfg['gdrive_id']:raise ValueError('Installed registry differs from specified official asset')
    path=resolve_path(cfg['checkpoint'])
    if not path.is_file():raise FileNotFoundError(path)
    payload=torch.load(path,map_location='cpu',weights_only=True)
    state=payload.get('state_dict',payload)
    state={k.removeprefix('module.').removeprefix('model.'):v for k,v in state.items()}
    model=entry['model']();model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/models/anchors/sehwag2021_proxy_r18.yaml')
    args=parser.parse_args();config=load_config(args.config);cfg=config['anchor'];path=resolve_path(cfg['checkpoint'])
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        session=requests.Session()
        response=session.get('https://docs.google.com/uc',params={'export':'download','confirm':'t','id':cfg['gdrive_id']},
                             stream=True,timeout=cfg['timeout_seconds'])
        response.raise_for_status()
        if 'text/html' in response.headers.get('Content-Type',''):
            form=DriveForm();form.feed(response.text)
            if not form.action or urlparse(form.action).hostname!='drive.usercontent.google.com' or form.fields.get('id')!=cfg['gdrive_id']:
                raise RuntimeError('Drive did not provide the expected public-file confirmation form')
            response.close()
            response=session.get(form.action,params=form.fields,stream=True,timeout=cfg['timeout_seconds'])
            response.raise_for_status()
        if 'text/html' in response.headers.get('Content-Type',''):raise RuntimeError('Drive returned HTML after confirmation')
        partial=path.with_suffix('.partial')
        with partial.open('wb') as handle:
            for chunk in response.iter_content(1024*1024):
                if chunk:handle.write(chunk)
        # Validate using the safe weight loader before adopting the download.
        torch.load(partial,map_location='cpu',weights_only=True)
        partial.rename(path)
    model=load_anchor(config)
    try:version=importlib.metadata.version('robustbench')
    except importlib.metadata.PackageNotFoundError:version='bundled_without_distribution_metadata'
    implementation=Path(inspect.getfile(type(model)))
    result={'name':cfg['name'],'registry':cfg['registry_source'],'gdrive_id':cfg['gdrive_id'],
            'checkpoint':str(path),'sha256':sha256_file(path),'bytes':path.stat().st_size,
            'robustbench_version':version,'architecture_source':str(implementation),
            'architecture_sha256':sha256_file(implementation),'strict_state_loading':True,
            'note':'External adversarially trained model; no claimed robustness number until locally evaluated.'}
    save_json(path.with_suffix('.json'),result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
