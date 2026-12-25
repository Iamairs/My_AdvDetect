"""Check the original GPU forward against FP32 convolutions. Keep all historic masks."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from experiment import (MODEL, OUT, TAGS, data, classifier, tensor, sections, identity, to_csv, require)
from evaluate047 import limits
from capture047 import scores

KEYS = ("derivative", "maha")


@torch.inference_mode()
def recompute(net, x, params, pace):
    # Get pre-logit inputs from the original model. Also use direct distances per class.
    h = []
    hook = net.backbone.fc.register_forward_pre_hook(lambda layer, args: h.append(args[0].cpu().numpy()))
    try:
        pred = np.concatenate([net(tensor(x[sl])).argmax(1).cpu().numpy() for sl in sections(len(x),pace)])
    finally:
        hook.remove()
    z = (np.concatenate(h)-params["mu"])/params["sd"]
    maha = np.minimum.reduce([np.sum(((z-mu) @ params["precision"])*(z-mu),1) for mu in params["means"]])
    return dict(pred=pred, derivative=z @ params["weights"][:,0], maha=maha)


def run():
    torch.set_num_threads(2)
    normal, net = data.clean("normal"), classifier()
    params = data.read_pack(OUT/"params.npz",dict(source=identity("fit.py")))
    rows, pace = [], data.Pace()
    for tag in ("normal", *TAGS, "external"):
        a = scores(tag)
        if tag=="normal":
            images = normal
        elif tag=="external":
            images = data.external()
        else:
            images = data.cached(MODEL, tag, normal)
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
            stricter = recompute(net, images, params, pace)
        data.store_pack(OUT/"fp32"/(tag+".npz"),stricter,
                        dict(source=identity("fit.py","precision047.py"),params=data.digest(OUT/"params.npz")))
        if tag=="normal":
            reference, old = stricter, a
            thresholds = {k:limits(stricter[k],a["fold"]) for k in KEYS}
        for k in KEYS:
            initial = a[k]>limits(old[k],old["fold"])[a["fold"]]
            hit = stricter[k]>thresholds[k][a["fold"]]
            sel = a["success"] if tag in TAGS else np.ones(len(hit),bool)
            still = sel & (stricter["pred"]!=a["label"]) if tag in TAGS else sel
            if tag in TAGS:
                still &= reference["pred"][a["ids"]]==a["label"]
            auc = np.nan
            if tag in TAGS:
                auc = roc_auc_score(np.r_[np.ones(sel.sum()),np.zeros(len(hit))],
                                    np.r_[stricter[k][sel],reference[k][a["ids"]]])
            rows.append(dict(tag=tag, method=k, n=len(hit), pred_diff=(a["pred"]!=stricter["pred"]).sum(),
                             original=sel.sum(), retained=still.sum(), changes=(initial[sel]!=hit[sel]).sum(),
                             prior=initial[sel].mean(), current=hit[sel].mean(), common=hit[still].mean(),
                             auroc=auc, max_sd=float(np.max(abs(stricter[k]-a[k]))/old[k].std())))
        print(tag,rows[-1]["pred_diff"],flush=True)
    print(to_csv("precision",rows).round(6).to_string(index=False))


if __name__=="__main__":
    run()
