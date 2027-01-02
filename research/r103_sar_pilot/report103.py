"""Keep native test negatives. Also compare the same attacked base IDs on matched panels."""
import csv
from functools import reduce
from sklearn.metrics import roc_auc_score
from evaluate103 import P,T,OUT,base,verify,signature,sha,np,NAMES,save
from audit103 import data


def write_csv(file,rows):
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def auc(x,y):
    s=np.sort(x)
    a=(np.searchsorted(s,y,'left')+np.searchsorted(s,y,'right')).mean()/(2*len(s))
    np.testing.assert_allclose(roc_auc_score(np.r_[np.zeros(len(x)),np.ones(len(y))],np.r_[x,y]),a)
    return a


def load(ds,name):
    p=OUT/ds/name
    v=verify(ds,name)
    info=base.read(p/'evaluation.json')
    assert info['sig']==signature(ds,name) and info['sha']==sha(p/'scores.npz')
    with np.load(p/'scores.npz') as f:
        a=dict(f)
    d=data(ds)
    np.testing.assert_array_equal(a['label'],d['y'][d['role']=='test'])
    if info['skip']:
        return info,None
    y=a['label']
    pred=a['normal_pred'][:,0]
    np.testing.assert_array_equal(np.flatnonzero(y==pred),a['attack_ids'])
    np.testing.assert_array_equal(a['success'],y[a['attack_ids']]!=a['attack_pred'][:,0])
    np.testing.assert_array_equal(base.cuts(a['cal'],True),info['cuts'])
    np.testing.assert_allclose(info['cuts'][:3],v['cuts'],rtol=1e-5)
    assert info['n']==len(y) and info['success']==int(a['success'].sum())
    return info,a


def indices(a):
    return a['attack_ids'][a['success']]


def measure(ds,name,info,a,subset=None):
    ok=a['success'].copy()
    if subset is not None:
        ok &= np.isin(a['attack_ids'],subset)
    ids=a['attack_ids'][ok]
    if not len(ids):
        return []
    x=a['normal_values']
    y=a['attack_values'][ok]
    w=a['normal_pred'][:,0]!=a['label']
    cuts=base.cuts(x)
    fp=np.array(info['cuts'])
    p=a['attack_pred'][ok]
    changed=(p!=p[:,:1]).any(1)
    clean=a['normal_pred']
    altered=(clean!=clean[:,:1]).any(1)
    np.testing.assert_allclose(y[~changed,0],y[~changed,1],rtol=1.e-5)
    assert ((x>cuts).mean(0)<=.05).all()
    rows=[]
    for j,method in enumerate(NAMES):
        pred=x[:,j]>fp[j]
        q=y[:,j]>cuts[j]
        rows.append(dict(dataset=ds,model=name,method=method,n=len(x),correct=info['correct'],
                         success=len(ids),accuracy=info['correct']/len(x),auroc=auc(x[:,j],y[:,j]),
                         tp5=int(q.sum()),tpr5=q.mean(),emp_fpr=(x[:,j]>cuts[j]).mean(),
                         fixed_tpr=(y[:,j]>fp[j]).mean(),fixed_fpr=pred.mean(),
                         noise_fpr=(a['noise'][:,j]>fp[j]).mean(),wrong_flag=int(pred[w].sum()),
                         correct_fpr=pred[~w].mean(),cos_normal=np.median(a['normal_cosine'][ids]),
                         cos_attack=np.median(a['attack_cosine'][ok]),paired_auc=auc(x[ids,j],y[:,j]),
                         feature_ratio=np.median(y[:,j])/np.median(x[ids,j]),
                         pixel_ratio=np.median(a['attack_pixel'][ok])/np.median(a['normal_pixel'][ids]),
                         switch_normal=altered.mean(),switch_attack=changed.mean(),
                         stable_positive=int((~changed).sum()),detected_stable=int(q[~changed].sum()),
                         fixed_threshold=fp[j],test_threshold=cuts[j]))
    return rows


def main():
    all_rows,matched,skipped=[],[],[]
    crossed={ds:{} for ds in P['datasets']}
    for name in T['models']:
        data_by_ds={}
        for ds in P['datasets']:
            info,a=load(ds,name)
            if a is None:
                skipped.append(dict(dataset=ds,model=name,accuracy=info['accuracy'],n=info['n']))
                continue
            data_by_ds[ds]=(info,a)
            crossed[ds][name]=(info,a)
            rows=measure(ds,name,info,a)
            all_rows.extend(rows)
            r=rows[0]
            print(ds,name,r['correct'],r['success'],*[round(r[k]*100,2) for k in ('accuracy','auroc','tpr5','fixed_tpr','fixed_fpr','noise_fpr')],
                  'cos',round(r['cos_normal'],2),round(r['cos_attack'],2),
                  'md vs static vs midpoint',*[round(t['auroc']*100,2) for t in (rows[0],rows[2],rows[3])])
        for group in [('m128','m64','m32'),('m128','sqrt128'),('sample_real','sample_synth')]:
            if any(ds not in data_by_ds for ds in group):
                continue
            common=reduce(np.intersect1d,[indices(data_by_ds[ds][1]) for ds in group])
            for ds in group:
                for r in measure(ds,name,*data_by_ds[ds],subset=common):
                    matched.append(dict(panel='-'.join(group),**r))
    for ds,group in crossed.items():
        if len(group)!=len(T['models']):
            continue
        common=reduce(np.intersect1d,[indices(a) for info,a in group.values()])
        for name,(info,a) in group.items():
            for r in measure(ds,name,info,a,subset=common):
                matched.append(dict(panel='same_base_models',**r))
    write_csv('metrics.csv',all_rows)
    write_csv('matched.csv',matched)
    save(OUT/'excluded.json',skipped)
    headers=['数据','分类器','正常总数','判对','成功受扰','准确率','AUROC','TPR@5%','固定TPR','固定FPR',
             '高斯误报','正常方向余弦','受扰方向余弦','原图MD的AUROC','中点替代的AUROC']
    result=[]
    for j in range(0,len(all_rows),len(NAMES)):
        r=all_rows[j]
        title=dict(sample_real='SAMPLE 实测',sample_synth='SAMPLE 仿真',atr='ATRNet-STAR 10类',
                   ship='OpenSARShip 3类',m128='MSTAR 128',m64='MSTAR 64',m32='MSTAR 32',
                   sqrt128='MSTAR 平方根128',photo='ImageNet 灰度128')[r['dataset']]
        vals=[title,r['model'],r['n'],r['correct'],r['success']]
        vals += [f"{100*r[k]:.2f}" for k in ('accuracy','auroc','tpr5','fixed_tpr','fixed_fpr','noise_fpr')]
        vals += [f"{r[k]:.3f}" for k in ('cos_normal','cos_attack')]
        vals += [f"{100*all_rows[j+i]['auroc']:.2f}" for i in (2,3)]
        result.append(dict(zip(headers,vals,strict=True)))
    write_csv('分类器与检测结果_百分数.csv',result)
    print('excluded',skipped)


if __name__=='__main__':
    main()
