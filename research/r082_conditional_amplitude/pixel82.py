"""Small gated conditional PixelCNN; masked context shared by both conditions."""
import math
import subprocess
import time

from model82 import (HERE, OUT, A, P, check, read, digest, locked, directions,
                     np, yaml, calibrate)
import torch
from torch import nn
from torch.nn import functional as F

C = yaml.safe_load((HERE / "pixel.yaml").read_text(encoding="utf-8"))
DEST = OUT / "pixel"
DEV = C["device"]


def setup():
    torch.manual_seed(C["seed"])
    torch.set_num_threads(A["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class Cooler:
    def __init__(self):
        self.peak, self.paused, self.last = 0, 0., 0.

    def __call__(self):
        spec = C["temperature"]
        if DEV != "cuda" or time.perf_counter() - self.last < spec["interval_seconds"]:
            return
        while True:
            value = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                encoding="utf-8")
            t = int(value.splitlines()[0])
            self.peak = max(self.peak, t)
            if t < spec["limit_c"]:
                self.last = time.perf_counter()
                return
            time.sleep(spec["pause_seconds"])
            self.paused += spec["pause_seconds"]


class CausalConv(nn.Conv2d):
    """The initial streams see previous rows, or the current row strictly to the left."""
    def __init__(self, cin, cout, size, vertical, first=False):
        check(size % 2 == 1, "odd kernel required")
        h = size // 2
        kernel = (size, size) if vertical else (1, size)
        super().__init__(cin, cout, kernel, padding=(h if vertical else 0, h))
        mask = torch.ones_like(self.weight)
        stop = h if first else h + 1
        if vertical:
            mask[:, :, stop:, :] = 0
        else:
            mask[:, :, :, stop:] = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


def gate(x):
    a, b = x.chunk(2, 1)
    return torch.tanh(a) * torch.sigmoid(b)


class GatedBlock(nn.Module):
    def __init__(self, width, dim, kernel):
        super().__init__()
        self.up = CausalConv(width, 2*width, kernel, True)
        self.left = CausalConv(width, 2*width, kernel, False)
        self.down = nn.Conv2d(2*width, 2*width, 1)
        self.out = nn.Conv2d(width, width, 1)
        self.condition = nn.Linear(dim, 4*width, bias=False)

    def forward(self, vertical, horizontal, z):
        add_up, add_left = self.condition(z)[:, :, None, None].chunk(2, 1)
        v = self.up(vertical) + add_up
        h = self.left(horizontal) + self.down(v) + add_left
        return vertical + gate(v), horizontal + self.out(gate(h))


class Pixel(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        n, width, k = C["bins"], C["channels"], C["initial_kernel"]
        self.start_v = CausalConv(n, width, k, True, first=True)
        self.start_h = CausalConv(n, width, k, False, first=True)
        self.stages = nn.ModuleList([GatedBlock(width, dim, C["kernel"])
                                     for _ in range(C["residual_blocks"])])
        self.head = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 1), nn.SiLU(),
                                  nn.Conv2d(width, n, 1))

    def forward(self, symbols, z):
        x = F.one_hot(symbols, C["bins"]).permute(0, 3, 1, 2).to(z.dtype)
        v, h = self.start_v(x), self.start_h(x)
        for layer in self.stages:
            v, h = layer(v, h, z)
        return self.head(h)

    def both(self, symbols, z):
        x = torch.cat([symbols, symbols])
        return self(x, torch.cat([z, torch.zeros_like(z)]))


def prepare(b, signed, par, rms=None):
    feat = directions(signed, par) - par["offset"]
    if rms is None:
        rms = float(np.sqrt(np.mean(feat**2)))
    check(np.isfinite(rms) and rms > 0, "feature scale")
    check(b.shape[1] == A["side"]**2 and b.min() >= 0 and b.max() <= 1, "blocks")
    y = torch.tensor(b, dtype=torch.float32).reshape(-1, A["side"], A["side"])
    symbols = (y*C["bins"]).long().clamp_max(C["bins"]-1)
    z = torch.tensor(feat/rms, dtype=torch.float32)
    return (symbols, z, y), rms


def scores(logits, symbols, target):
    labels = torch.cat([symbols, symbols])
    losses = F.cross_entropy(logits, labels, reduction="none")
    bins = (torch.arange(C["bins"], device=logits.device) + .5) / C["bins"]
    mean = (logits.softmax(1) * bins[None, :, None, None]).sum(1)
    out = []
    for values in (losses, (mean - torch.cat([target, target])).square()):
        given, hidden = values.double().mean((1, 2)).chunk(2, 0)
        out.extend([given - hidden, given, hidden])
    return torch.stack(out, 1)


@torch.inference_mode()
def predict(net, group, cool):
    net.eval()
    parts = []
    for start in range(0, len(group[0]), C["batch"]):
        cool()
        symbols, z, y = [a[start:start+C["batch"]].to(DEV) for a in group]
        val = scores(net.both(symbols, z), symbols, y)
        parts.append(val.cpu().numpy())
    out = np.concatenate(parts)
    check(np.isfinite(out).all() and out.shape[1] == len(C["scores"]), "scores")
    return out


def signature():
    return {name:digest(HERE/name) for name in ("pixel82.py", "train82.py", "pixel.yaml")}


def frozen():
    par = locked()
    lock = read(DEST / "lock.json")
    check(lock["code"] == signature() and lock["linear"] == digest(OUT/"lock.json"), "source")
    for path, sha in lock["files"].items():
        check(sha == digest(DEST/path), path)
    net = Pixel()
    net.load_state_dict(torch.load(DEST/"best.pt", map_location="cpu", weights_only=True))
    cuts = np.array(lock["cut"])
    with np.load(DEST/"source.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(cuts, calibrate(saved["cal17"]))
    return net.eval().requires_grad_(False).to(DEV), par, lock["rms"], cuts
