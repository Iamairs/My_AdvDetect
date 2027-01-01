"""Offline direction analysis on the exact three-view branches."""
from probe99 import OrbitProbe
from orbit99 import (np,torch,inputs,DEV,OUT,old,load_scores,check,save,paced,FIELDS)
from inputs91 import panels,summary_groups,indices,S
from compare91 import equal_sides
from ablate99 import DEST

TARGET = DEST/"方向分析"


@torch.inference_mode()
def observe():
    TARGET.mkdir(parents=True,exist_ok=True)
    d = old.reader()
    pace = d.Pace()
    nets = {mode:OrbitProbe(mode,3) for mode in ("scaled","flow")}
    cache = {m:[] for m in nets}
    for m,net in nets.items():
        net.model.backbone.avgpool.register_forward_hook(lambda layer,args,y,mode=m:cache[mode].append(y))
    parent = {m:load_scores(dest) for m,dest in (("flow",OUT),("scaled",DEST))}
    for tag,x,meta in inputs.evaluation_inputs(d):
        bundle = {}
        for m,net in nets.items():
            lock,data = parent[m]
            record = data[tag]
            for field in FIELDS:
                np.testing.assert_array_equal(record[field],meta[field])
            saved = []
            for b in torch.from_numpy(x).split(12):
                with paced(pace):
                    out = net(b.to(DEV))
                    h = torch.cat(cache[m]).view(len(b),3,-1)
                    cache[m].clear()
                    drift = ((h[:,1:]-h[:,:1])/net.scale)@net.factor
                    sq = drift.square().sum(2)
                    cosine = torch.nn.functional.cosine_similarity(drift[:,0],drift[:,1])
                    size = sq.mean(1)
                    magnitude = drift.mean(1).square().sum(1)
                    fixed_score = magnitude*4/9
                    same = (out["all_pred"]==out["pred"][:,None]).all(1)
                    torch.testing.assert_close(fixed_score[same],out["score"][same],rtol=.001,atol=.0003)
                    saved.append(torch.stack([cosine,size,magnitude,fixed_score,out["score"],same.float()],1)
                                 .cpu().numpy())
            arr = np.concatenate(saved)
            np.testing.assert_allclose(arr[:,4],record["values"][:,lock["methods"].index(net.key)],
                                       rtol=.002,atol=.0003)
            if m=="scaled":
                np.testing.assert_allclose(arr[:,3],record["values"][:,lock["methods"].index("scaled_uncentered_3")],
                                           rtol=.002,atol=.0003)
            bundle[m]=arr
        np.savez_compressed(TARGET/(tag+".npz"),**bundle)
        print(tag,len(x))


def report():
    rows,matched,update = [],[],[]
    parent,data = load_scores(DEST)
    j,k = [parent["methods"].index(name) for name in ("scaled_uncentered_3","scaled_3")]
    ct = indices(data["normal"]["values"],S["alpha"])
    for mode in ("flow","scaled"):
        book,cases = {},{}
        for tag,r in data.items():
            with np.load(TARGET/(tag+".npz"),allow_pickle=False) as z:
                book[tag]=z[mode]
            cos,size,mag,base,alert,same = book[tag].T
            q = np.quantile(cos,[.1,.5,.9])
            check(len(cos)==len(r["pred"]) and (mag/size<=1.0001).all(),"valid identities")
            rows.append(dict(kind=mode,group=tag,n=len(cos),cos10=q[0],cos50=q[1],cos90=q[2],
                             avg_energy=np.median(size),retained=np.median(mag/size),endpoint=np.median(mag)))
            if mode=="scaled":
                y = r["scaled_pred"][:,[0,1,-1]]
                always = (y!=r["label"][:,None]).all(1)
                early,late = r["values"][:,j]>ct[j],r["values"][:,k]>ct[k]
                update.append(dict(group=tag,n=len(y),added=(late&~early).sum(),lost=(~late&early).sum(),
                                   added_true=(late&~early&~always).sum(),same=same.sum(),
                                   same_hits=(late&(same>0)).sum(),never=always.sum(),never_hits=(late&always).sum()))
        ref = book["normal"]
        for s,a,g in panels():
            pos = book[g]
            i,o,w = equal_sides(pos[:,1:2],ref[:,1:2],20)
            dif = pos[i,None,:5]-ref[o,:5]
            cases[s,a] = (((dif>0)+.5*(dif==0))*w[:,:,None]).sum(1)
        for s,a,attacks in [(s,a,[a]) for s,a,_ in panels()]+list(summary_groups()):
            probs = np.concatenate([cases[s,t] for t in attacks])
            rates = np.mean(probs,axis=0) if len(probs) else [""]*5
            matched.append(dict(kind=mode,source=s,conditions=a,matched=len(probs),
                           **dict(zip(["cos","size","magnitude","base","alert"],rates))))
            if a in ("eight","six"):
                print(mode,s,a,len(probs),rates)
    save(TARGET/"endpoints.csv",rows)
    save(TARGET/"matched.csv",matched)
    save(TARGET/"correction.csv",update)


if __name__=="__main__":
    observe()
    report()
