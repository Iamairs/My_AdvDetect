"""检测函数只能读当前单图。标签只在拟合统计参数时使用。"""
import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from base074 import (TR, S, SEEDS, DEV, op, b, check, paced, load_probe)
import conditional073 as cond
from score073 import chunks
from score071 import distance_fit, distance

ALIAS = {"R": "resnet18", "V": "vgg19", "P": "pixel", "F": "fixed"}
PROBES = {code + ("" if k == 0 else "2"): (seed, name)
          for k, seed in enumerate(SEEDS) for code, name in ALIAS.items() if k == 0 or name != "fixed"}
COLUMNS = S["simple"] + [k + "_" + s for k in PROBES for s in S["primary"] + S["diagnostic"]]
check(set(ALIAS.values()) == set(TR["variants"]) and cond.P["ridge"] == S["ridge"], "methods")
check(len(COLUMNS) == len(set(COLUMNS)), "column collision")


def probes():
    return {k: load_probe(*v) for k, v in PROBES.items()}


def vectors(x, readout, nets, pace=None):
    f, z = readout(x)
    out = dict(signed=f, z=z, pred=z.argmax(1))
    shifts = {}
    for name, probe in nets.items():
        if pace is not None:
            torch.cuda.synchronize()
            pace()
        y = op.mirror(x, probe, parity=S["parity"])
        g, q = readout(y)
        shifts[name] = (y-x).flatten(1)
        out["delta_" + name] = g-f
        out[name + "_response"] = (g-f).square().mean(1)
        out[name + "_move"] = shifts[name].square().mean(1).sqrt()
        out[name + "_after"] = q.argmax(1)
    # 只作配对解释，同一张图两种操作的夹角和距离从不进入检测分数。
    for a, c in (("R", "V"), ("R2", "V2"), ("R", "R2"), ("V", "V2"),
                 ("R", "P"), ("V", "P"), ("R", "F"), ("V", "F")):
        if a in shifts and c in shifts:
            out[f"cos_{a}_{c}"] = cosine_similarity(shifts[a], shifts[c])
            out[f"dist_{a}_{c}"] = (shifts[a]-shifts[c]).square().mean(1).sqrt()
    return out


@torch.inference_mode()
def capture(x, readout, nets, pace):
    rows = []
    for a, n in chunks(x):
        with paced(pace):
            part = vectors(a, readout, nets, pace)
            rows.append({k: v[:n].cpu() for k, v in part.items()})
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def state(v, basis):
    return {"score": v["z"].double() @ basis}


def differences(v):
    return {name: v["delta_" + name].double() for name in PROBES}


def fit(v, y):
    check(len(y) == 512 and len(torch.unique(y)) == 10, "ordinary fitting set")
    signed = v["signed"].double()
    basis = torch.linalg.qr((torch.eye(10, dtype=torch.double)-0.1)[:, :9]).Q
    return dict(basis=basis, stats=cond.fit(state(v, basis), differences(v), y),
                md=distance_fit(signed, S["ridge"], y))


def score(v, stats):
    # r073 的同一联合估计。使用原图预测类，反射后类别只作解释。
    pred = v["z"].argmax(1)
    out = cond.score(state(v, stats["basis"]), differences(v), pred, stats["stats"])
    vals = {"md": distance(v["signed"], stats["md"], pred), "score_state": out["score_state"]}
    for k in PROBES:
        vals[k + "_response"] = v[k + "_response"]
        for s in cond.TYPES:
            vals[k + "_" + s] = out[k + "_score_" + s]
    check(set(vals) == set(COLUMNS), "score columns")
    return vals


def arrays(v, stats):
    scores = score(v, stats)
    # 归档逐图分数和诊断信息。训练/测试均不用图号、标签或同批图来评分。
    rows = {k: t.detach().cpu().numpy() for k, t in {**v, **scores}.items()}
    check(all(np.isfinite(a).all() for a in rows.values()), "numerics")
    return rows


def model_ids(nets):
    return {k: sum(x.numel() for x in m.parameters()) if m is not None else 0 for k, m in nets.items()}
