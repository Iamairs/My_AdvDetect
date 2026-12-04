"""Re-render a completed fusion report without changing experiment status."""
import argparse
import sys
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch
from advdetect.utils.artifacts import choose_device
from advdetect.utils.config import load_config,resolve_path
from research.r015_sar_benchmark.core import load_data
from research.r015_sar_benchmark.reporting import report_fusion
from scripts.studies.sar_benchmark.resume_robust import prime_budget


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);args=parser.parse_args()
    directory=resolve_path(args.run_dir);config=load_config(directory/'config.yaml')
    torch.set_num_threads(config['cpu_threads']);device=choose_device(config['device'])
    data,_,_=load_data(config)
    methods=torch.load(directory/'frozen_detectors.pt',map_location=device,weights_only=False)['methods']
    prime_budget(methods,data['evaluation'][0][0][None].to(device),config['fusion']['solver_max_iter'])
    report_fusion(config,directory,methods,data,device)
    print('RENDERED='+str(directory),flush=True)


if __name__=='__main__':
    main()
