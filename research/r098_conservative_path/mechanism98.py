"""Post-hoc scale and threshold decomposition, with parent-scene resampling."""
import yaml
from field98 import HERE, OUT, np, check, load_scores, save
from inputs91 import old, panels, indices, S, summary_groups
from intervals82 import resample
from report91 import paired_intervals

A = yaml.safe_load((HERE/"mechanism.yaml").read_text(encoding="utf-8"))
TARGET = OUT/"解释分析"


def decomposition(lock,data):
    pos = [lock["methods"].index("end_"+str(i)) for i in range(1,5)]
    neg = data["normal"]["values"][:,pos].astype(float)
    W = resample(data,A["repeats"],A["seed"])
    W = {k:np.vstack([np.ones(len(v[0]),dtype=np.int16),v.astype(np.int16)]) for k,v in W.items()}
    n = W["normal"].sum(1)
    rank = n-np.floor(n*S["alpha"]).astype(int)
    medians,cuts = [],[]
    for x in neg.T:
        order = np.argsort(x)
        cdf = np.cumsum(W["normal"][:,order],axis=1)
        lo,hi,cut = [x[order[(cdf < k[:,None]).sum(1)]] for k in ((n+1)//2,n//2+1,rank)]
        medians.append((lo+hi)/2)
        cuts.append(cut)
    med,cut = np.stack(medians,1),np.stack(cuts,1)
    np.testing.assert_allclose(med[0],np.median(neg,axis=0))
    np.testing.assert_allclose(cut[0],indices(neg,S["alpha"]))
    check((med>0).all(),"positive median")
    rel = cut/med
    rows,intervals,cases = [],[],{}
    for tag,row in data.items():
        y = row["values"][:,pos].astype(float)
        ratios = y/med[0]
        for j,angle in enumerate(A["angles"]):
            q = np.quantile(ratios[:,j],[.10,.25,.5,.75,.90])
            rows.append(dict(group=tag,n=len(y),angle=angle,normal_median=med[0,j],
                             cut5=cut[0,j],relative_cut=rel[0,j],hit=(y[:,j]>cut[0,j]).mean(),
                             **dict(zip(("p10","q1","median","q3","p90"),q))))
    save(TARGET/"relative.csv",rows)

    def summarize(value,src,cond):
        for k,v in value.items():
            lo,hi = np.percentile(v[1:],[2.5,97.5])
            intervals.append(dict(source=src,conditions=cond,measure=k,value=v[0],low=lo,high=hi))
        if cond=="eight" or (src=="resnet18" and cond in ("cw","deepfool","fgsm_4_255","fgsm_8_255")):
            print(cond,np.round([100*value[t][0] for t in ("overall","sample","cut")],3))
    for s,t,g in panels():
        m = data[g]["values"][:,pos]
        weight = W[g]
        denom = weight.sum(1)
        def tpr(point,line):
            threshold = cut[:,point] if point==line else rel[:,line]*med[:,point]
            return (weight*(m[None,:,point]>threshold[:,None])).sum(1)/denom
        aa,ab,ba,bb = tpr(0,0),tpr(0,3),tpr(3,0),tpr(3,3)
        sample = .5*((ba-aa)+(bb-ab))
        threshold = .5*((ab-aa)+(bb-ba))
        np.testing.assert_allclose(sample+threshold,bb-aa,atol=1.e-12)
        cases[s,t] = dict(early=aa,late=bb,overall=bb-aa,sample=sample,cut=threshold)
        summarize(cases[s,t],s,t)
    for s,c,attacks in summary_groups():
        summarize({k:np.mean([cases[s,t][k] for t in attacks],axis=0) for k in cases[s,attacks[0]]},s,c)
    save(TARGET/"decompose.csv",intervals)

def switches(lock,data):
    keys = lock["methods"]
    j,k = [keys.index(v) for v in ("mean_4","variable_center")]
    src = old.reader().records()["cal17"]
    seen = np.array([r["model_split"]=="train" for r in src])
    check(seen.sum()==352 and len(src)==409,"source overlap")
    with np.load(OUT/"source.npz",allow_pickle=False) as f:
        cal = f["cal17"]
    cuts = np.array(lock["cuts"])
    np.testing.assert_array_equal(np.sort(cal,axis=0)[389], cuts)
    controls = []
    for key in A["methods"]:
        idx = keys.index(key)
        for part,mask in (("train",seen),("val",~seen)):
            controls.append(dict(method=key,split=part,n=mask.sum(),fp=(cal[mask,idx]>cuts[idx]).sum()))
    save(TARGET/"calibration.csv",controls)
    rows = []
    for name,ref in (("roc5",indices(data["normal"]["values"],S["alpha"])),("fixed",cuts)):
        for group,r in data.items():
            y = r["choices"][:,1:9]
            changed = (y != r["pred"][:,None]).any(1)
            a,b = r["values"][:,j]>ref[j],r["values"][:,k]>ref[k]
            rows.append(dict(rule=name,group=group,n=len(a),changed=changed.sum(),base=a.sum(),
                             centered=b.sum(),new=(~a&b).sum(),lost=(a&~b).sum(),
                             gained_switch=(~a&b&changed).sum(),lost_switch=(a&~b&changed).sum(),
                             new_correct=(~a&b&(y==r["label"][:,None]).any(1)).sum(),
                             same_prediction=(~changed&b).sum(),changed_missed=(changed&~b).sum()))
    save(TARGET/"switches.csv",rows)


if __name__ == "__main__":
    TARGET.mkdir(exist_ok=True)
    frozen,groups = load_scores(OUT)
    switches(frozen,groups)
    decomposition(frozen,groups)
    spec = dict(primary={},controls=A["paired"],bootstrap=dict(repeats=A["repeats"],seed=A["seed"]))
    paired_intervals(TARGET,frozen,groups,spec)
