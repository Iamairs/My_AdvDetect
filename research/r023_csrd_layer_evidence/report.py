"""Verify and summarize the complementary-evidence selector."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/r018_aspect_reference'))
from layer_evidence import CASES,MODELS,read

NAMES = dict(zip(MODELS,('ResNet18','MobileNetV1','ViT-Tiny/16'),strict=True))
MODES = dict(shared='共同拟合',mean='逐层均值',max='最异常单层',hybrid='共同与单层双证据')


def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def auc(a,b):
    n,m = len(a),len(b)
    return (rankdata(np.r_[a,b])[n:].sum()-m*(m+1)/2)/(m*n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out = parser.parse_args().run
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    lock_file = out/'locked_before_cache.json'
    lock = read(lock_file)
    audit = read(out/'verification.json')
    assert not lock['cache_opened']
    assert hashlib.sha256(lock_file.read_bytes()).hexdigest()==audit['normal_lock_sha256']
    choices = lock['choices']
    data,dev = [csv_rows(out/f'{k}.csv') for k in ('evaluation','development')]
    s = {(r['model'],r['mode'],r['layers'],r['condition']):r for r in data}
    d = {(r['model'],r['mode'],r['layers']):r for r in dev}
    split = read(out/'split.json')
    cal,ev = [np.asarray(split[k]) for k in ('calibration','evaluation')]
    rate = cfg['target_fpr']
    count = 0
    for model in MODELS:
        for mode,kept in choices[model].items():
            path = kept['path']
            assert path[-1]==kept['layers']
            tpr_and_auc = [(float(d[model,mode,k]['proxy_tpr']),float(d[model,mode,k]['proxy_auc'])) for k in path]
            assert all(b>a for a,b in zip(tpr_and_auc,tpr_and_auc[1:]))
        with np.load(out/f'{model}_scores.npz',allow_pickle=False) as z:
            pred,labels = z['pred'][:,ev],z['labels'][ev]
            for r in [x for x in data if x['model']==model]:
                score = z[f"{r['mode']}__{r['layers']}"]
                clean = score[0,len(cal):]
                i = CASES.index(r['condition'])+1
                test = score[i,len(cal):][(pred[0]==labels)&(pred[i]!=labels)]
                freeze = np.sort(score[0,:len(cal)])[int(np.ceil((len(cal)+1)*(1-rate)))-1]
                matched = np.sort(clean)[-1-int(len(ev)*rate)]
                assert np.isclose(float(r['auroc']),auc(clean,test))
                assert np.isclose(float(r['auroc_all']),auc(clean,score[i,len(cal):]))
                for k,tau in (('matched',matched),('frozen',freeze)):
                    assert np.count_nonzero(test>tau)==int(r[f'{k}_hits'])
                    assert np.count_nonzero(clean>tau)==int(r[f'{k}_fp'])
                count += 1
    assert count==len(data)
    (out/'independent_check.json').write_text(json.dumps(dict(status='passed',evaluations=count,greedy_traces=12),indent=2)+'\n',
                                             encoding='utf-8')

    def avg(model,mode,layers,typ='matched'):
        values = [s[model,mode,layers,case] for case in CASES]
        return float(np.mean([int(x[f'{typ}_hits'])/int(x['n']) for x in values]))

    lines = ['# 同预算的跨层证据选层与融合','',
             '依据正常原图的错类参考拒绝率做四折分场景评估。每换一个候选组合都保持总维数 96，'
             '逐层分数与共同拟合使用相同的参考身份。先加能增加代理检出的层，再检查能否删除已选层。'
             '共同与单层双证据取标准化共同分数与逐层最高分数的最大值，需额外算逐层拟合。'
             '全部方法冻结后才打开缓存。属于主试验后的同数据探索复评。','',
             '## 同误报的评价表现','',
             '| 分类器 | 固定共享 L234 | 共同拟合自动选层 | 逐层均值自动选层 | 最异常单层自动选层 | 双证据自动选层 |',
             '|---|---:|---|---|---|---|']
    for model in MODELS:
        cells = []
        for mode in MODES:
            k = choices[model][mode]['layers']
            cells.append(f"L{k} · {avg(model,mode,k):.2%}")
        lines.append(f"| {NAMES[model]} | {avg(model,'shared','234'):.2%} | "+" | ".join(cells)+" |")
    lines += ['', '## 冻结阈值表现与评价上界','',
              '每格先列独立校准后正常实际误报数和平均 TPR，再列该评分的评价集事后最高同误报 TPR。'
              '评价上界只用于定位选层和评分的差距。', '',
              '| 分类器 | 固定共享 L234 | 共同拟合自动选层 | 逐层均值 | 最异常单层 | 双证据 |',
              '|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        base = s[model,'shared','234',CASES[0]]
        cells = []
        for mode in MODES:
            k = choices[model][mode]['layers']
            candidates = [key for m,v,key in d if (m,v)==(model,mode)]
            pk = min(candidates,key=lambda a:(-avg(model,mode,a),a))
            rec = s[model,mode,k,CASES[0]]
            cells.append(f"{rec['frozen_fp']} / {avg(model,mode,k,'frozen'):.2%}；L{pk} · {avg(model,mode,pk):.2%}")
        lines.append(f"| {NAMES[model]} | {base['frozen_fp']} / {avg(model,'shared','234','frozen'):.2%} | "+" | ".join(cells)+" |")
    lines += ['', f'独立核对 {count} 条评价指标与 12 条选层路径。','',
              '- [冻结前的选层路径](locked_before_cache.json)',
              '- [交叉拟合代理分数](development.csv)',
              '- [全部评价指标](evaluation.csv)',
              '- [逐图增减与场景重采样区间](paired.csv)',
              '- [独立核验](independent_check.json)','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'{count} metric rows independently verified',flush=True)


if __name__=='__main__':
    main()
