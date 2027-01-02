"""Normal-only conditional model for the free coefficient of each 2x2 block."""
import copy
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "r088_cross_classifier"))
import common88 as base
from common88 import (torch, np, setup, check, digest, hash_array, write, read,
                      paced, Source, DEVICE as DEV)

P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT, T, A = ROOT / P["output"], P["train"], P["sample"]
nn, F = torch.nn, torch.nn.functional


def signature():
    return {p.name: digest(p) for p in [HERE / "protocol.yaml", HERE / "detail102.py",
                                        base.HERE / "common88.py", base.HERE / "protocol.yaml"]}


def split(x):
    # Orthonormal Haar. Work in 8-bit amplitude units without rounding.
    n, c, h, w = x.shape
    a, b, d, e = (F.pixel_unshuffle(x, 2) * (A["grid"] / 2)).reshape(n, c, 4, h//2, w//2).unbind(2)
    return a+b+d+e, a-b+d-e, a+b-d-e, a-b-d+e


def color(c):
    if c == 1:
        return torch.ones((1, 1), device=DEV)
    q = torch.tensor([[1., 1., 1.], [1., -1., 0.], [1., 1., -2.]], device=DEV)
    return F.normalize(q, dim=1)


def transform(q, x):
    return F.conv2d(x, q[:, :, None, None])


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.f = nn.Sequential(nn.SiLU(), nn.Conv2d(w, w, 3, padding=1),
                               nn.SiLU(), nn.Conv2d(w, w, 1))

    def forward(self, x):
        return x + self.f(x)


class Detail(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.register_buffer("q", color(c))
        w = T["width"]
        self.net = nn.Sequential(nn.Conv2d(c + 2, w, 3, padding=1), Block(w), Block(w),
                                 nn.SiLU(), nn.Conv2d(w, 2*c, 1))
        self.register_buffer("center", torch.zeros(1, c+2, 1, 1))
        self.register_buffer("scale", torch.ones_like(self.center))
        self.register_buffer("unit", torch.ones(1, c, 1, 1))

    def extract(self, x):
        coarse, h, v, diag = split(x)
        inputs = torch.cat((transform(self.q, coarse), h.mean(1, True), v.mean(1, True)), 1)
        return inputs, transform(self.q, diag)

    def norm_fit(self, data):
        context, detail = data
        dims = (0, 2, 3)
        self.center.copy_(context.mean(dims, keepdim=True))
        self.scale.copy_(context.std(dims, keepdim=True).clamp_min(T["floor_255"]))
        self.unit.copy_(detail.abs().mean(dims, keepdim=True).clamp_min(T["floor_255"]))

    def forward(self, context):
        x = (context - self.center) / self.scale
        mean, raw = self.net(x).chunk(2, 1)
        return mean * self.unit, T["floor_255"] + F.softplus(raw) * self.unit

    def loss(self, context, target):
        mu, scale = self(context)
        return ((target-mu).abs()/scale + scale.log()).mean()


def fit(ds):
    src = Source(ds)
    path = OUT / ds
    path.mkdir(parents=True, exist_ok=True)
    if (path / "fit.json").exists():
        restore(src)
        print(ds, "fit verified")
        return
    sig = signature()
    torch.manual_seed(T["seed"])
    train, dev = [torch.from_numpy(src.images(k)[0]).to(DEV) for k in ("fit", "dev")]
    net = Detail(train.size(1)).to(DEV)
    data = net.extract(train)
    val = net.extract(dev)
    net.norm_fit(data)
    del train, dev
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"])
    history, best = [], np.inf
    batch = T["batch"][ds]
    for j in range(T["epochs"]):
        total = 0.
        net.train()
        for idx in torch.randperm(len(data[0]), device=DEV).split(batch):
            with paced(src.pace):
                opt.zero_grad(set_to_none=True)
                loss = net.loss(data[0][idx], data[1][idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                total += loss.item() * len(idx)
        decay.step()
        net.eval()
        with torch.no_grad():
            score = sum(net.loss(a, b).item()*len(a) for a, b in
                        zip(val[0].split(batch), val[1].split(batch))) / len(val[0])
        check(np.isfinite(score), "loss")
        if score < best:
            best, chosen, state = score, j+1, copy.deepcopy(net.state_dict())
        history.append(dict(epoch=j+1, fit=total/len(data[0]), dev=score))
        print(ds, j+1, round(history[-1]["fit"], 6), round(score, 6), flush=True)
    check(sig == signature(), "settings changed")
    torch.save({k: v.cpu() for k, v in state.items()}, path/"model.pt")
    write(path/"fit.json", dict(code=sig, weight=digest(path/"model.pt"), identity=src.identity,
          history=history, selected=chosen, torch=str(torch.__version__), peak=src.pace.maximum,
          fit=len(data[0]), dev=len(val[0]), count=sum(p.numel() for p in net.parameters())))


def restore(src):
    path = OUT / src.ds
    meta = read(path/"fit.json")
    check(meta["code"] == signature() and meta["identity"] == src.identity and
          meta["weight"] == digest(path/"model.pt"), "training identity")
    net = Detail(1 if src.ds == "mstar" else 3)
    net.load_state_dict(torch.load(path/"model.pt", map_location="cpu", weights_only=True))
    return net.to(DEV).requires_grad_(False).eval()


if __name__ == "__main__":
    setup()
    for ds in sys.argv[1:] or P["datasets"]:
        fit(ds)
