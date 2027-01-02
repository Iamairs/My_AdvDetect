"""Attribute score changes to prediction switches. Historical scores are read only."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data103 import P,OUT,ROOT,np,sha
import json
import yaml


def cut(v):
    return np.sort(v,axis=0)[len(v)-int(len(v)*.05)-1]


def switches(clean,obs,pr,pa):
    a,b=clean[:,:2],obs[:,:2]
    u=(pr!=pr[:,:1]).any(1)
    v=(pa!=pa[:,:1]).any(1)
    high=a[:,0]>cut(a)[0]
    for q,w in [(a,u),(b,v)]:
        np.testing.assert_allclose(q[~w,0],q[~w,1],rtol=1.e-5,atol=1.e-7)
    return dict(n=len(a),success=len(b),normal_switch=int(u.sum()),attack_switch=int(v.sum()),
                fp5=int(high.sum()),fp5_switch=int((u&high).sum()),tp5=int((b[:,0]>cut(a)[0]).sum()),
                held_tp5=int((b[:,1]>cut(a)[1]).sum()),raw_tpr=(b[:,0]>cut(a)[0]).mean(),
                held_tpr=(b[:,1]>cut(a)[1]).mean(),raw_cut=cut(a)[0],held_cut=cut(a)[1])


def history():
    data=[]
    for ds in P['datasets']:
        for name in P['train']['models']:
            file=OUT/ds/name/'scores.npz'
            meta=json.loads((file.parent/'evaluation.json').read_text(encoding='utf-8'))
            assert sha(file)==meta['sha']
            if meta['skip']:
                continue
            with np.load(file) as f:
                ok=f['success']
                r=switches(f['normal_values'],f['attack_values'][ok],f['normal_pred'],f['attack_pred'][ok])
                data.append(dict(group=ds,model=name,condition='pgd10',**r))
    ref=yaml.safe_load((ROOT/'research/r088_cross_classifier/protocol.yaml').read_text(encoding='utf-8'))
    for name in ref['mstar']['targets']:
        base=ROOT/ref['output']/'mstar'/name
        cfg=json.loads((base/'lock.json').read_text(encoding='utf-8'))
        assert cfg['link']['names'][:2]==['within_md','held_md']
        for tag in ['normal',*ref['mstar']['conditions']]:
            path=base/'scores'/(tag+'.npz')
            assert sha(path)==json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['sha']
            with np.load(path) as f:
                if tag=='normal':
                    x,pr=f['values'],f['views']
                else:
                    ok=f['valid']
                    r=switches(x,f['values'][ok],pr,f['views'][ok])
                    data.append(dict(group='archive_mstar',model=name,condition=tag,**r))
    a=pd.DataFrame(data)
    a.to_csv(OUT/'switches.csv',index=False,encoding='utf-8-sig')
    print(a.query("condition=='cw' or (group=='atr' and model=='resnet18')").to_string(index=False))


def draw():
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    df=pd.read_csv(OUT/'metrics.csv',encoding='utf-8-sig')
    names=['SAMPLE 实测','SAMPLE 仿真','OpenSARShip 三类','ATRNet-STAR 十类',
           'MSTAR 128','MSTAR 64','MSTAR 32','MSTAR 平方根 128','ImageNet 灰度 128']
    labels=['条件重采样','固定类别中心','只看原图']
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.0),sharey=True)
    for ax,arch,title in zip(axes,P['train']['models'],['ResNet18','MobileNetV2']):
        p=df[df.model==arch].pivot(index='dataset',columns='method',values='tpr5')
        mat=100*p.loc[P['datasets'],['within_md','held_md','ordinary_md']].to_numpy()
        ax.imshow(mat,cmap='Blues',aspect='auto',vmin=0,vmax=100)
        ax.set_title(title,fontsize=14,pad=15)
        ax.set_xticks(range(3),labels,fontsize=11)
        ax.set_yticks(range(len(names)),names,fontsize=11)
        ax.tick_params(length=0,pad=8)
        for (y,x),val in np.ndenumerate(mat):
            ax.text(x,y,f'{val:.1f}',color='white' if val>63 else '#192d49',ha='center',va='center',fontsize=11)
        for j in [3.5,7.5]:
            ax.axhline(j,color='white',lw=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle('相同检测规则换分类器后，能检出多少成功受扰图？',fontsize=17,y=.97)
    fig.subplots_adjust(left=.20,right=.98,top=.82,bottom=.16,wspace=.09)
    fig.text(.2,.036,'测试 ROC 上的 TPR@5%（%）。PGD 8/255，10 步。各组 120 至 160 张正常图，成功张数因模型而异。',fontsize=10,color='#445671')
    fig.savefig(OUT/'跨数据与分类器对照.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    history()
    draw()
