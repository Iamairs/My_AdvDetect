"""单张 MSTAR 线性幅度图的检测。矩阵版只需冻结分类器、条件重采样器和一个矩阵。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

HERE=Path(__file__).resolve().parent


def default_folder():
    def cfg(name):
        return yaml.safe_load((HERE/name).read_text(encoding="utf-8"))["output"]
    return HERE.parents[1]/cfg("protocol.yaml")/cfg("compact.yaml")


def load_chip(filename,side,levels):
    path=Path(filename)
    if path.suffix.lower()==".npy":
        a=np.load(path,allow_pickle=False)
    else:
        with Image.open(path) as im:
            if im.mode!="L" or im.size!=(side,side):
                raise ValueError("需要原始尺寸的单通道灰度图。")
            a=np.asarray(im)
    if a.shape not in ((side,side),(1,side,side),(1,1,side,side)):
        raise ValueError("只支持单张 128×128 幅度图。")
    if a.dtype==np.uint8:
        a=a.astype(np.float32)/levels
    if not np.issubdtype(a.dtype,np.floating) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError("幅度图须为 uint8 或范围在 [0,1] 的有限浮点数。")
    return np.array(a,dtype=np.float32,copy=True).reshape(1,1,side,side)


class SingleDetector:
    def __init__(self,folder,mode="matrix",device="cuda"):
        self.folder=Path(folder)
        self.spec=json.loads((self.folder/"lock.json").read_text(encoding="utf-8"))
        if mode not in ("matrix","neural"):
            raise ValueError(mode)
        self.mode=mode
        self.threshold=self.spec["cuts"][self.spec["methods"].index(mode)]
        self.device=torch.device(device)
        if self.device.type=="cuda":
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True

        def checked(key):
            p=self.folder/key
            if hashlib.sha256(p.read_bytes()).hexdigest()!=self.spec["files"][key]:
                raise ValueError("文件校验失败 "+key)
            return p

        with checked("measure.pt").open("rb") as f:
            self.measure=torch.jit.load(f,map_location=self.device).eval()
        if mode=="matrix":
            self.q=torch.from_numpy(np.load(checked("matrix.npy"),allow_pickle=False)).to(self.device)
        else:
            with checked("neural.pt").open("rb") as f:
                self.net=torch.jit.load(f,map_location=self.device).eval()

    @torch.inference_mode()
    def detect(self,x):
        side=self.spec["chip_size"]
        if x.shape!=(1,1,side,side) or x.dtype!=np.float32 or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
            raise ValueError("输入必须是形状为 (1,1,128,128) 的 float32 幅度图，范围 [0,1]。")
        # JIT fusion alters some halfway rounding cases in the detail sampler.
        with torch.jit.optimized_execution(False):
            h,y=self.measure(torch.from_numpy(np.ascontiguousarray(x)).to(self.device))
            if self.mode=="matrix":
                z=h-self.measure.means[y]
                delta=z[:,0]-z[:,1:].mean(1)
                value=((delta@self.q)*delta).sum(1)
            else:
                value=self.net(h,y)
        score=float(value.item())
        if not np.isfinite(score):
            raise ValueError("检测分数非有限值。")
        return dict(method=self.mode,prediction=self.spec["classes"][y[0,0].item()],
                    score=score,threshold=self.threshold,alarm=score>self.threshold)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip",help="128×128 的灰度 PNG 或单图 NPY")
    parser.add_argument("--mode",choices=["matrix","neural"],default="matrix")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--folder",type=Path,default=default_folder())
    args=parser.parse_args()
    det=SingleDetector(args.folder,args.mode,args.device)
    x=load_chip(args.chip,det.spec["chip_size"],det.spec["grid"])
    print(json.dumps(det.detect(x),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
