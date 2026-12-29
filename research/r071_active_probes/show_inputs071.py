"""An ordinary validation chip; signed differences share a common visual scale."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from base071 import (P, OP, T, OUT, DEV, INFO, digest, write, setup, load_clean, source_data, checked_model,
                     split, net_features, check, hash_array)
from fit071 import learned
from probes071 import plans, proj_draws, swap_views, reduce_a, split_bands

FONT = Path("C:/Windows/Fonts")
TEXT, SOFT, PAGE, DARK = "#1a3039", "#4d646c", "#f5f5f1", "#152e3a"
NEUTRAL, NEGATIVE, POSITIVE = "#15242c", "#52c7ff", "#ffb358"


def font(size, bold=False):
    return ImageFont.truetype(str(FONT/("msyhbd.ttc" if bold else "msyh.ttc")), size=size)


def rgb(code):
    return np.asarray([int(code[i:i+2], 16) for i in (1,3,5)], dtype=float)


def tile(x, s, difference=False):
    v = x.detach().cpu().numpy()[0,0].astype(float)
    if difference:
        weight = np.minimum(np.abs(v) * 255 / 10, 1)[..., None]
        ink = np.where(v[..., None] < 0, rgb(NEGATIVE), rgb(POSITIVE))
        arr = rgb(NEUTRAL) * (1 - weight) + weight * ink
    else:
        arr = np.sqrt(np.clip(v,0,1)) * 255
    im = Image.fromarray(np.rint(arr).astype(np.uint8)).convert("RGB")
    return im.resize((s,s), Image.Resampling.NEAREST)


@torch.no_grad()
def illustration():
    setup()
    seed = T["seeds"][0]
    net, d = checked_model(), source_data()
    g = plans(DEV)
    models = {name:learned(seed, name) for name in T["steps"]}
    x, labels = load_clean(d, "dev")
    x = x[:1]
    idx = int(split(d)["dev"][0])
    name = INFO["classes"][int(labels[0])]
    z, h = net_features(net,x)
    sampled = proj_draws(x,models["proj"],g["proj"])[0]
    swapped = swap_views(x, g["swap"])
    mask = g["cancel"][:1]
    reduced = reduce_a(x,mask)
    after, _ = models["cancel"](reduced,mask,net_features(net,reduced)[0]-z)
    coarse = torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(x,2),scale_factor=2)
    states = x + OP["interact"]["factor"]*(coarse-x)*g["interact"][0]
    low, step = split_bands(x,models["conflict"](x))
    amount = OP["conflict"]["steps"][-1]
    v = models["invariant"](x)
    rows = [
        ("保留行列和","第 1 次条件采样",sampled[:,0],"另一次条件采样",sampled[:,1]),
        ("区域同向性","同时交换全部像素对",swapped[:,0],"只交换第一组",swapped[:,1]),
        ("异区补偿","先减弱 A 区细节",reduced,"再补偿 B 区",after),
        ("非线性作用","只减弱第一处细节",states[:1],"同时处理两处",states[2*OP["interact"]["pairs"] : 2*OP["interact"]["pairs"]+1]),
        ("结构与细节","减弱细节 75%",torch.lerp(x,low,amount),"减弱结构对比 75%",x+amount*step),
        ("学习稳定干预","第一条学习方向",v[:,0],"正交的第二条方向",v[:,1]),
    ]
    W, H = 1512, 1542
    page = Image.new("RGB", (W,H), PAGE)
    pen = ImageDraw.Draw(page)
    def label(x,y,t,n=24,bold=False,color=TEXT):
        pen.text((x,y),t,font=font(n,bold),fill=color,anchor="lt")
    label(50,40,"六种干预分别改变了哪里",48,True)
    label(52,118,f"MSTAR   /   {name}   /   17° 正常开发图   /   图号 {idx}",25,False,SOFT)
    label(52,166,"每一行都从右上角这张图出发。两个示例各放一张处理图和一张与原输入的差值图。",24)
    label(52,213,"灰度图为便于观察做了平方根显示。差值共用同一色标，超过 ±10 级的变化显示为端点颜色。",22,False,SOFT)
    page.paste(tile(x,210),(1256,37))
    label(52,272,"差值",21,True)
    for j in range(300):
        w = (j - 150)/150
        ink = rgb(POSITIVE if w > 0 else NEGATIVE)
        c = (1-abs(w))*rgb(NEUTRAL)+abs(w)*ink
        pen.line((127+j,270,127+j,296),fill=tuple(np.rint(c).astype(int)))
    label(125,305,"−10",17)
    label(273,305,"0",17)
    label(400,305,"+10",17)
    label(508,273,"单位为灰度级，1 级等于输入幅度的 1/255。",22)
    stats = []
    for j,(title,s1,y1,s2,y2) in enumerate(rows):
        top = 355 + j*193
        pen.line((48,top,1460,top),fill="#d3d9d7",width=2)
        label(54, top+49, str(j+1).zfill(2), 22,True,"#0a746b")
        label(52, top+96, title, 27,True)
        for k,(caption,y) in enumerate(((s1,y1),(s2,y2))):
            start = 279 + 601*k
            page.paste(tile(y,162),(start,top+15))
            page.paste(tile(y-x,162,True),(start+174,top+15))
            rms = float((y-x).square().mean().sqrt()*255)
            rate = float(((y-x).abs()>1e-6).float().mean())
            check(float(y.min())>=-1e-6 and float(y.max())<=1+1e-6,title)
            label(start+353,top+41,caption,21,True)
            label(start+353,top+86,f"改动均方根 {rms:.2f} 级",19,False,SOFT)
            label(start+353,top+123,f"变化位置 {rate:.1%}",19,False,SOFT)
            stats.append(dict(method=title,variant=caption,rms_255=rms,fraction=rate))
    target = OUT/"results"/"六种干预示意.png"
    target.parent.mkdir(exist_ok=True,parents=True)
    page.save(target)
    write(target.with_suffix(".json"),dict(index=idx,group="dev",category=name,hash=digest(target),
                                            original=hash_array(x.cpu().numpy()),examples=stats))
    print(target, name, idx, flush=True)


if __name__ == "__main__":
    illustration()
