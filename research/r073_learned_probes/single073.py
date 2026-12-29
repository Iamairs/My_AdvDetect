"""B、H 和 I 的单图检测接口。调用时不需要归档攻击或对照图片。"""

import numpy as np
import torch

from ops073 import base as b, mirror, tail, trunk
from fit073 import SEEDS, path
from calibrate073 import locked as main_limits
from ordinary073 import files as h_files
import measure_h073 as h
import conditional073 as i
from ops073 import BlindCentre

OPTIONS = ("mirror", "sensor", "sensor_class_joint", "sensor_score_joint")
RULES = {"fixed": "cal_main", "strict": "cal_strict", "source": "cal17_main", "source_strict": "cal17_strict"}


class Detector:
    """The measurement uses one image, one small reflection net and two frozen ResNet passes."""

    def __init__(self, method="sensor_score_joint", rule="fixed", seed=SEEDS[0], net=None):
        b.check(method in OPTIONS and rule in RULES and seed in SEEDS, "unknown detector or calibration")
        b.setup(seed)
        self.method = method
        self.net = b.checked_model() if net is None else net
        self.probe = BlindCentre()
        self.stats = None
        if method == "mirror":
            meta = main_limits(seed)
            pt = path(seed, "mirror")
        else:
            pt = h_files(seed)[0]
            if method == "sensor":
                meta = h.check_cal(seed)
            else:
                i.fixed()
                meta = i.check_cal(seed)
                self.stats = torch.load(i.files(seed)[0], map_location=b.DEV, weights_only=True)
        self.probe.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
        self.probe.to(b.DEV).eval().requires_grad_(False)
        self.cut = meta["limits"][RULES[rule]][method]

    def score(self, x):
        b.check(x.ndim == 4 and x.shape[1:] == (1, 128, 128) and x.dtype == torch.float32, "input tensor")
        y = mirror(x, self.probe)
        first, _, z = tail(self.net, trunk(self.net, x))
        last, _, after = tail(self.net, trunk(self.net, y))
        delta = last - first
        if self.stats is None:
            s = delta.square().mean(1)
        else:
            state = i.coordinates(first.double(), z.double(), self.stats["projection"])
            a = "class" if self.method == "sensor_class_joint" else "score"
            meta = self.stats["stats"]
            anchor = meta[a]
            cls = z.argmax(1)
            current = (state[a] - anchor["mean"][cls]) / anchor["rms"]
            params = meta["sensor_" + a]
            response = params["response"]
            change = (delta.double() - response["mean"][cls]) / response["rms"]
            error = change - current @ params["beta"]
            s = i.sq(current, anchor["inv"]) + i.sq(error, params["inv"])
        return s, z, after

    @torch.inference_mode()
    def __call__(self, image):
        x = np.asarray(image)
        if x.shape == (128, 128):
            x = x[None]
        b.validate(x[None])
        first = torch.from_numpy(np.array(x[None], copy=True)).to(b.DEV)
        value, pred, after = self.score(first)
        score = float(value[0])
        return dict(
            method=self.method,
            score=score,
            threshold=self.cut,
            alarm=score > self.cut,
            prediction=int(pred[0].argmax()),
            after=int(after[0].argmax()),
        )
