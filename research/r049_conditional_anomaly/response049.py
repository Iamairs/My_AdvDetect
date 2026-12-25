"""A local gain derivative and symmetric radiometric probes, without a restored image."""
import time
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from base049 import (OUT, Q, P, TAGS, data, require, inputs, blocks, classifier, arrays, tensor,
                     to_numpy, sources, config, compare, pilot_part)
from geometry048 import gaussian, centered
from base048 import trunk

C = config("response.yaml")
SOURCE = sources("response049.py", "response.yaml")


def forward(net, x):
    b = net.backbone
    a = b.layer4[0](b.layer3(b.layer2(b.layer1(b.maxpool(trunk(net,x))))))
    r = b.layer4[1]
    z = r.bn2(r.conv2(r.relu(r.bn1(r.conv1(a))))) + a
    h = b.avgpool(z.relu()).flatten(1)
    return dict(a_pos=a.mean((2,3)), b_raw=z.mean((2,3)), b_pos=h, logits=b.fc(h))


def batch(net,x):
    f, gain = torch.func.jvp(lambda v:forward(net,v), (x,), (x,))
    rank = f["logits"].topk(2,dim=1).indices
    def margin(z):
        a = z.gather(1,rank)
        return a[:,0]-a[:,1]
    obs = dict(pred=rank[:,0], gain_gap=margin(gain["logits"]))
    for k in C["features"]:
        obs[k+"_base"] = f[k]
        obs[k+"_gain"] = gain[k]
        obs[k+"_intercept"] = f[k]-gain[k]
    for label, scale in C["scales"].items():
        delta = x*(1-x)*scale
        plus, minus = forward(net,x+delta), forward(net,x-delta)
        for k in C["features"]:
            obs[k+"_"+label+"_even"] = f[k]-(plus[k]+minus[k])*.5
            if label+"_odd" in C["readouts"]:
                obs[k+"_"+label+"_odd"] = (plus[k]-minus[k])*.5
        u = margin(f["logits"]-plus["logits"])
        v = margin(f["logits"]-minus["logits"])
        obs[label+"_drop"] = .5*(u+v)
        obs[label+"_both"] = torch.minimum(u,v)
        obs[label+"_fall"] = torch.maximum(u,v)
        obs[label+"_abs"] = .5*(u+v).abs()
    return obs


@torch.no_grad()
def observe(net,x,pace):
    return arrays([to_numpy(batch(net,tensor(x[i]))) for i in blocks(len(x),pace)])


def models(a):
    return {k:gaussian(v,a["label"]) for k,v in a.items() if v.ndim == 2}


def scores(a, params):
    out = {k:v for k,v in a.items() if v.ndim == 1}
    out["gain_abs"] = abs(a["gain_gap"])
    out["gain_negative"] = -a["gain_gap"]
    out["gap"] = -np.diff(np.sort(a["logits_base"],axis=1)[:,-2:]).ravel()
    for k,g in params.items():
        h = centered(a[k],g)-g["means"][a["pred"]]
        out[k+"_md"] = ((h @ g["prec"])*h).sum(1)
        out[k+"_norm"] = np.linalg.norm(a[k].astype(float),axis=1)
    return out


def run():
    start = time.perf_counter()
    normal, net, pace = data.clean("normal"), classifier(), data.Pace()
    items = {}
    for tag in ("fit","normal",*TAGS):
        x,ctx = inputs(tag,normal)
        if tag != "fit":
            x = x[ctx["fold"] == Q["reference_fold"]]
            ctx = pilot_part(ctx)
        a = observe(net,x,pace)
        if tag == "fit":
            params = models(dict(a,label=ctx["label"]))
        else:
            require(np.array_equal(ctx["pred"],a["pred"]),"prediction mismatch "+tag)
            s = scores(a,params)
            items[tag] = dict(ctx, **s)
            data.store_pack(OUT/"response"/(tag+".npz"),items[tag],dict(tag=tag,source=SOURCE))
        print(tag, round(time.perf_counter()-start,1), pace.maximum, flush=True)
        del x,a
    tbl = compare(items,[k for k in s if k!="pred"],"pilot_response")
    print((tbl.head(10)*100).round(2).to_string())
    print((tbl.loc[C["focus"]]*100).round(2).to_string())


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(Q["threads"]):
        run()
