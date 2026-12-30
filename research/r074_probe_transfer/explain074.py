"""事后解释已有响应类内距离。无训练、无新判决，无检测分数方向或阈值变更。"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from base074 import TARGETS, S, check, unpack, write, signatures, stamp
from metrics074 import REPORT, cal, ev, save

PROBES=("R","V","P","F")


def factor(delta,pred,supplied,mu,scale,precision):
    # 保持原预测类别参照。把同一二次型分解为长度平方与单位方向的二次型。
    centered=(delta.astype(np.float64)-mu[pred])/scale
    l2sq=np.einsum("ij,ij->i",centered,centered)
    check((l2sq>0).all(),"zero response around class centre")
    axis=centered/np.sqrt(l2sq[:,None])
    weight=np.einsum("ij,ij->i",axis@precision,axis)
    np.testing.assert_allclose(l2sq*weight,supplied,rtol=5e-9,atol=1.e-10)
    return l2sq,weight


def factors(g,stats,probe):
    ref=stats["stats"][probe+"_score"]["response"]
    a,b=factor(g["delta_"+probe],g["pred"],g[probe+"_change"],
               ref["mean"].numpy(),float(ref["rms"]),ref["inv"].numpy())
    return {"length2":a,"weight":b,"change":g[probe+"_change"],"raw":g[probe+"_response"]}


def centre_shift(delta,mu,pred,original_pred):
    # 只作恒等式核对。把当前响应相对于原类别中心的位置，移到当前类别中心。
    old=delta.astype(float)-mu[original_pred]
    change=mu[original_pred]-mu[pred]
    current=old+change
    old2=np.einsum("ij,ij->i",old,old)
    shift2=np.einsum("ij,ij->i",change,change)
    final2=np.einsum("ij,ij->i",current,current)
    check((old2>0).all() and (final2>0).all(),"empty direction")
    cross=2*np.einsum("ij,ij->i",old,change)
    np.testing.assert_allclose(old2+shift2+cross,final2,rtol=1.e-9,atol=1.e-15)
    return dict(centre_geometric_ratio=np.exp(np.mean(np.log(final2/old2))),
                centre_larger=int((final2>old2).sum()),centre_switches=int((pred!=original_pred).sum()),
                shift_length_median=np.median(np.sqrt(shift2/final2)))


def summarize_group(target,tag,code,g,vars0,vars1):
    mask=g["fold"]>0
    ids=g["ids"][mask]
    out=dict(target=target,tag=tag,probe=code,n=len(ids),scenes=len(np.unique(g["scene"][mask])))
    for k,y in vars1.items():
        x=vars0[k][ids].astype(float)
        a=y[mask].astype(float)
        check((x>0).all() and (a>0).all(),(tag,k))
        ratios=a/x
        out.update({k+"_base_median":np.median(x),k+"_sample_median":np.median(a),
                    k+"_larger":int((a>x).sum()),k+"_median_ratio":np.median(ratios),
                    k+"_geometric_ratio":np.exp(np.mean(np.log(ratios)))})
    np.testing.assert_allclose(out["length2_geometric_ratio"]*out["weight_geometric_ratio"],
                               out["change_geometric_ratio"],rtol=1.e-8)
    return out


def explain(target,tags):
    rows=[]
    normal=ev.normal(target)
    np.testing.assert_array_equal(normal["ids"],np.arange(len(normal["ids"])))
    stats=torch.load(cal.DEST/target/"fit.pt",map_location="cpu",weights_only=True)
    base={code:factors(normal,stats,code) for code in PROBES}
    for tag in tags:
        if tag=="external":
            continue
        g=unpack(ev.path(target,tag))
        for k in ["scene","label","fold"]:
            np.testing.assert_array_equal(normal[k][g["ids"]],g[k])
        for code in PROBES:
            terms=factors(g,stats,code)
            result=summarize_group(target,tag,code,g,base[code],terms)
            main=g["fold"]>0
            orig=normal["pred"][g["ids"][main]]
            mu=stats["stats"][code+"_score"]["response"]["mean"].numpy()
            result.update(centre_shift(g["delta_"+code][main],mu,g["pred"][main],orig))
            rows.append(result)
    return rows


def run():
    lock=ev.complete()
    rows=[]
    for t in TARGETS:
        rows.extend(explain(t,ev.groups(t)))
        print(stamp(),"verified factorization",t,len(rows),flush=True)
    df=save("response_factors",rows)
    print(df[df.tag.isin(S["conditions"]) & df.probe.isin(["R","V"])][
        ["target","tag","probe","raw_geometric_ratio","length2_geometric_ratio",
         "weight_geometric_ratio","change_geometric_ratio"]].round(3).to_string(index=False))
    write(REPORT/"response_factors.json",dict(evaluation=lock,code=signatures("explain074.py"),
          at=stamp(),n=len(rows),terms="Each side is centered on its own predicted class."))


if __name__=="__main__":
    with threadpool_limits(2):
        run()
