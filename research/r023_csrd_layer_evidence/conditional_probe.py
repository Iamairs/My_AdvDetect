"""Exploratory conditional-residual selection from frozen normal score arrays."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/r018_aspect_reference'))
from layer_evidence import CASES,MODELS,bootstrap,read,table


def scale(raw,fit):
    median,upper = np.quantile(fit,[.5,.9],axis=0)
    return (raw-median)/np.maximum(upper-median,1e-6)


def components(joint,layers,fit,classes):
    sj = np.log1p(np.maximum(joint,0))
    sl = np.log1p(np.maximum(layers,0))
    fit_anchor = sj[fit,classes[fit]]
    fit_layers = sl[fit,classes[fit]]
    anchor = scale(sj,fit_anchor)
    separate = scale(sl,fit_layers)
    x = anchor[fit,classes[fit]]
    y = separate[fit,classes[fit]]
    coef = np.linalg.lstsq(np.column_stack((np.ones(len(x)),x)),y,rcond=None)[0]
    resid = separate-coef[0]-anchor[...,None]*coef[1]
    ref = resid[fit,classes[fit]]
    return anchor,np.maximum(scale(resid,ref),0),np.maximum(separate,0),coef,ref


def reduce(anchor,residual,subset,weight=.3):
    return anchor if not subset else anchor+weight*np.max(residual[...,list(subset)],axis=-1)


def objective(sets,truth,pred,runner,groups,seed,fpr,folds):
    choices = {k:[] for k in sets}
    for a,b in StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(np.arange(len(truth)),truth,groups):
        good = b[pred[b]==truth[b]]
        negatives = np.arange(sets[()][a[0],b[0]].shape[1])!=truth[good,None]
        for key,folds_scores in sets.items():
            cube = folds_scores[a[0],b[0]]
            normal = cube[a,pred[a]]
            t = np.sort(normal)[-1-int(len(normal)*fpr)]
            second = cube[good,runner[good]]
            hardest = cube[good][negatives].reshape(len(good),-1).min(1)
            choices[key].append((float(np.mean([np.mean(second>t),np.mean(hardest>t)])),
                                 float(np.mean([roc_auc_score(np.r_[np.zeros(len(b)),np.ones(len(x))],
                                      np.r_[cube[b,pred[b]],x]) for x in (second,hardest)]))))
    return {k:tuple(np.mean(v,axis=0)) for k,v in choices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out = parser.parse_args().run
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    source = ROOT/cfg['source_run']
    split = read(out/'split.json')
    dev,cal,ev = [np.asarray(split[k]) for k in ('development','calibration','evaluation')]
    h = len(cal)
    groups_all = read(source/'split.json')
    if groups_all!=split:
        raise ValueError('Scene split changed')
    # Recover scene membership from original conversion provenance, with no cached scores open.
    records = {r['output']:r for r in read(ROOT/cfg['dataset']/'conversion_manifest.json')['records']}
    test = ROOT/cfg['dataset']/'test'
    scenes = np.array([records[p.relative_to(test.parent).as_posix()]['parent_scene']
                       for p in sorted(test.glob('*/*.png'))])
    if len(scenes)!=len(dev)+len(cal)+len(ev) or set(scenes[dev])&set(scenes[ev]):
        raise ValueError('Invalid scene provenance')
    subsets = [k for n in range(4) for k in itertools.combinations(range(3),n)]
    locked,models,development = {},{},[]
    fpr,folds,seed = cfg['target_fpr'],cfg['normal_folds'],cfg['seed']
    for model in MODELS:
        with np.load(source/f'{model}_normal_selection.npz',allow_pickle=False) as z, np.load(
            out/f'{model}_normal_atoms.npz',allow_pickle=False) as atoms:
            if not np.array_equal(z['ids'],dev):
                raise ValueError('Normal development IDs changed')
            logits,truth = z['logits'],z['labels']
            pred,runner = np.argsort(-logits,axis=1,kind='stable')[:,:2].T
            joint = z['score__234/96']
            layers = np.stack([atoms[f'atom__{j}_32'] for j in (2,3,4)],axis=-1)
            kg = list(StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(
                np.arange(len(truth)),truth,scenes[dev]))
            evals = {k:{} for k in subsets}
            for a,b in kg:
                baseline,innovations,*_ = components(joint,layers,a,pred)
                for k in subsets:
                    evals[k][a[0],b[0]] = reduce(baseline,innovations,k)
            proxy = objective(evals,truth,pred,runner,scenes[dev],seed,fpr,folds)
            current,trace = (),[[]]
            while len(current)<3:
                cand = [k for k in subsets if len(k)==len(current)+1 and set(current)<set(k)]
                best = min(cand,key=lambda k:(-proxy[k][0],-proxy[k][1],k))
                if proxy[best]<=proxy[current]:
                    break
                current = best
                trace.append([k+2 for k in current])
            for k,score in proxy.items():
                development.append(dict(model=model,layers=''.join(str(i+2) for i in k) or 'anchor',
                                        proxy_tpr=score[0],proxy_auc=score[1]))
            normal = np.arange(len(truth))
            _,_,_,coef,ref = components(joint,layers,normal,pred)
            sj = np.log1p(joint[normal,pred])
            sm,sh = np.quantile(sj,[.5,.9])
            rm,rh = np.quantile(ref,[.5,.9],axis=0)
            models[model] = (current,sm,sh-sm,coef,rm,rh-rm)
            locked[model] = dict(anchor='234',added=[i+2 for i in current],path=trace)
    (out/'conditional_locked.json').write_text(json.dumps(dict(choices=locked,cache_scores_opened=False),
                                                          indent=2)+'\n',encoding='utf-8')
    table(out/'conditional_development.csv',development)
    report,paired = [],[]
    for model in MODELS:
        chosen,med,iqr,coef,rm,rr = models[model]
        with np.load(out/f'{model}_scores.npz',allow_pickle=False) as z:
            if not np.array_equal(scenes,z['scenes']):
                raise ValueError('Cached scene order differs from normal scene provenance')
            arr = {k:z[f'mean__{k}'] for k in ('123','124','134','234')}
            total = sum(arr.values())
            recovered = np.stack([total-3*arr[k] for k in ('234','134','124','123')],axis=-1)
            for k in arr:
                actual = recovered[...,[int(i)-1 for i in k]].max(axis=-1)
                if not np.allclose(actual,z[f'max__{k}'],atol=1e-10,rtol=0):
                    raise ValueError('Individual 32D scores were not recovered exactly')
            anchor = (np.log1p(z['shared__234'])-med)/max(iqr,1e-6)
            layers = recovered[...,1:]
            residual = layers-coef[0]-anchor[...,None]*coef[1]
            residual = np.maximum((residual-rm)/np.maximum(rr,1e-6),0)
            tests = dict(anchor=anchor,conditional=reduce(anchor,residual,chosen),
                         unconditioned=reduce(anchor,np.maximum(layers,0),chosen))
            np.savez_compressed(out/f'{model}_conditional_scores.npz',**tests)
            pred,truth = z['pred'][:,ev],z['labels'][ev]
            trials = {}
            for role,score in tests.items():
                scores = score[0,h:]
                cutoff = np.sort(scores)[-1-int(len(ev)*fpr)]
                frozen = np.sort(score[0,:h])[int(np.ceil((h+1)*(1-fpr)))-1]
                trials[role] = score[:,h:]>cutoff
                for i,case in enumerate(CASES,1):
                    mask = (pred[0]==truth)&(pred[i]!=truth)
                    positive = score[i,h:][mask]
                    report.append(dict(model=model,role=role,condition=case,layers=locked[model]['added'],
                                       n=len(positive),matched_hits=int((positive>cutoff).sum()),
                                       frozen_hits=int((positive>frozen).sum()),frozen_fp=int((scores>frozen).sum()),
                                       auroc=float(roc_auc_score(np.r_[np.zeros(len(scores)),np.ones(len(positive))],
                                                                  np.r_[scores,positive]))))
            for role in ('conditional','unconditioned'):
                for i,case in enumerate(CASES,1):
                    mask = (pred[0]==truth)&(pred[i]!=truth)
                    a,b = trials[role][i,mask],trials['anchor'][i,mask]
                    diff = a.astype(float)-b
                    lo,hi = bootstrap(diff,scenes[ev[mask]],cfg['bootstrap_repeats'],seed)
                    paired.append(dict(model=model,role=role,condition=case,n=len(diff),gained=int((a&~b).sum()),
                                       lost=int((b&~a).sum()),tpr_delta=diff.mean(),ci_low=lo,ci_high=hi))
    table(out/'conditional_evaluation.csv',report)
    table(out/'conditional_paired.csv',paired)
    lines = ['# 条件残差补充证据诊断','',
             '主模块在只用正常图自动选择后仍未改进，因此依照轨迹研究的条件残差思路做第二次探索。'
             '锚为固定 L234 共同拟合。以正常原图拟合各层分数可由共同分数解释的部分，再对正残差做前向选择。'
             '只加代理表现改善的层，固定系数 0.3，不使用对抗输入定系数。'
             '总特征预算仍为每层 32 维共 96 维。相邻层原始向量转移不是本实验对象。','',
             '| 分类器 | 新增层 | 原共享同误报 TPR | 条件残差同误报 TPR | 直接加入各层分数的同误报 TPR |',
             '|---|---|---:|---:|---:|']
    for model in MODELS:
        vals = []
        for k in ('anchor','conditional','unconditioned'):
            v = [r for r in report if (r['model'],r['role'])==(model,k)]
            vals.append(f"{np.mean([r['matched_hits']/r['n'] for r in v]):.2%}")
        lines.append(f"| {model} | {locked[model]['added']} | "+" | ".join(vals)+" |")
    lines += ['', '由同宽度的四个三层均值恢复单层分数。已与全部三层最大值逐元素核对。'
              '条件残差对照使用同样的层和预算。此结果为在同数据上的顺序探索。','',
              '- [冻结层选择](conditional_locked.json)',
              '- [缓存评价明细](conditional_evaluation.csv)',
              '- [配对与场景重采样区间](conditional_paired.csv)','']
    (out/'conditional_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Conditional probe completed with {len(report)} evaluation rows',flush=True)


if __name__=='__main__':
    main()
