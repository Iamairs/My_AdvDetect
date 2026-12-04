"""Improve only distribution displays; original full-range PNGs stay intact."""
import argparse
import json
import sys
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch
from advdetect.utils.config import resolve_path
from advdetect.utils.artifacts import save_json,sha256_file
from research.r015_sar_benchmark.reporting import log_score_distributions


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);args=parser.parse_args()
    suite=resolve_path(args.run_dir)
    for child in json.loads((suite/'children.json').read_text(encoding='utf-8')):
        directory=resolve_path(child['directory'])
        normal=torch.load(directory/'normal_scores.pt',map_location='cpu',weights_only=False)
        raw_plot=directory/'figures/score_distributions.png';before=sha256_file(raw_plot)
        log_score_distributions(directory,normal['scores'],normal['thresholds'])
        if sha256_file(raw_plot)!=before:
            raise AssertionError('Original distribution image was changed')
        path=directory/'研究结果.md';text=path.read_text(encoding='utf-8')
        original='![分数分布](figures/score_distributions.png)'
        replacement='![分数分布](figures/score_distributions_log1p.png)\n\n图按正常分类正确/攻击成功口径绘制。为保留所有长尾样本并展开主体，横轴显示log(1+S)，阈值同步变换；判决和指标仍使用原分数。[原尺度全范围图](figures/score_distributions.png)。'
        path.write_text(text.replace(original,replacement),encoding='utf-8')
        save_json(directory/'distribution_display_audit.json',{'all_samples_retained':True,'display_transform':'log1p',
                  'original_full_range_plot_unchanged':True,'raw_plot_sha256':before,'numeric_metric_files_modified':False})
    print('DISTRIBUTION_DISPLAYS_RENDERED='+str(suite),flush=True)


if __name__=='__main__':
    main()
