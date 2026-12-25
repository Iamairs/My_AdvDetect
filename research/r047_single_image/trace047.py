"""Compare score changes along existing image pairs. Never used for training or evaluation."""
import numpy as np
import torch
import yaml

from experiment import HERE, OUT, MODEL, data, identity, classifier, require, sections, tensor, to_csv
from capture047 import scores
from methods import forward
from evaluate047 import limits

TRACE = yaml.safe_load((HERE/"trace.yaml").read_text(encoding="utf-8"))


@torch.inference_mode()
def trace():
    tags = TRACE["pair"]
    pace, net = data.Pace(), classifier()
    normal, ref = data.clean("normal"), scores("normal")
    cut = limits(ref["derivative"], ref["fold"])
    params = data.read_pack(OUT/"params.npz", dict(source=identity("fit.py")))
    paired = data.read_pack(OUT/"paired_only.npz",
                            dict(source=identity("fit.py","capture047.py","diagnose.py")))
    ids = np.intersect1d(*(paired[t+"_ids"] for t in tags))
    y = ref["label"][ids]
    x0, base = normal[ids], ref["derivative"][ids]
    thresh = cut[ref["fold"][ids]]
    rows = []
    for tag in tags:
        score = scores(tag)
        # Ensure paired indices refer to the same images, even for non-monotone cache order.
        to_pos = {v:i for i,v in enumerate(score["ids"])}
        ix = np.array([to_pos[v] for v in ids])
        require(np.all(score["success"][ix]), "matching failed")
        which = {v:i for i,v in enumerate(paired[tag+"_ids"])}
        local = paired[tag+"_pred"][[which[v] for v in ids]]
        x1 = data.cached(MODEL, tag, normal)[ix]
        for f in TRACE["fraction"]:
            if f in (0,1):
                s, pred = (base, ref["pred"][ids]) if f==0 else (score["derivative"][ix], score["pred"][ix])
            else:
                features, predictions = [], []
                for sl in sections(len(ids),pace):
                    x = torch.lerp(tensor(x0[sl]),tensor(x1[sl]),float(f))
                    h,z = forward(net,x)
                    predictions.append(z.argmax(1).cpu().numpy())
                    features.append(h.cpu().numpy())
                s = ((np.concatenate(features)-params["mu"])/params["sd"]) @ params["weights"][:,0]
                pred = np.concatenate(predictions)
            rows.append(dict(tag=tag, fraction=f, n=len(ids), linear=f*local.mean(),
                             mean=(s-base).mean(), median=np.median(s-base), positive=(s>base).mean(),
                             wrong=(pred!=y).mean(), alarm=(s>thresh).mean()))
        print(tag, len(ids), flush=True)
    print(to_csv("trace",rows).round(5).to_string(index=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    trace()
