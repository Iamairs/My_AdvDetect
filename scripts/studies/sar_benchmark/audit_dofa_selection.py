"""Check actual frozen DoFA choices against the paper's small-front rule."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.utils.artifacts import save_json
from advdetect.utils.config import resolve_path
from research.r015_sar_benchmark.dofa_selection import select_front


def audit(directory):
    saved=json.loads((directory/'dofa_search.json').read_text(encoding='utf-8'))
    expected=select_front(saved['pareto_front'])
    matches=saved['selected_scan']==expected['scan']
    result={'front_size':len(saved['pareto_front']),'frozen_selected_scan':saved['selected_scan'],
            'paper_rule_selected_scan':expected['scan'],'matches_paper_rule':matches,
            'three_member_interpretation':'Eq16; paper text specifies 1, 2 and >3 but omits exactly 3'}
    save_json(directory/'dofa_selection_audit.json',result)
    if not matches:
        raise AssertionError('Frozen DoFA choice differs from the paper small-front rule; evaluate correction separately')
    print('DOFA_SELECTION_AUDIT='+str(directory),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    args=parser.parse_args();directory=resolve_path(args.run_dir)
    if (directory/'children.json').is_file():
        for child in json.loads((directory/'children.json').read_text(encoding='utf-8')):
            audit(resolve_path(child['directory']))
    else:
        audit(directory)


if __name__=='__main__':
    main()
