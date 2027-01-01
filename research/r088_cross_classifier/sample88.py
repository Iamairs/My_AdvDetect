"""Identical 2x2 conditional resampling for grayscale and RGB, with tied channel weights."""
import sys
import time

from common88 import (A, R, OUT, DEVICE, old, torch, np, read, write, check, digest, hash_array, signature,
                      paced, setup, Source, DATASETS)
from probes071 import predictor, polytope, conditional_loss, EPS, proj_draws
from fit071 import saved, learned
from torch.nn import functional as F

T = A["rgb_training"]


def checker(x, parity=0):
    j = torch.arange(x.size(-1)//2, device=x.device)
    return ((j[:, None]+j[None]) % 2 == parity)[None, None]


def objective(net, x, parity):
    mono = x.reshape(-1, 1, *x.shape[-2:])
    mask = checker(mono, parity)
    context, _, span, t, _ = polytope(mono, mask)
    return conditional_loss(net(context), t, mask & (span > EPS)).mean()


class Sampler:
    def __init__(self, ds, net):
        s = 64 if ds == "mstar" else 16
        self.net = net
        g = torch.Generator(device=DEVICE).manual_seed(A["seed_draws"])
        self.u = torch.rand((1, s, s, A["draws"]), device=DEVICE, generator=g)

    @torch.inference_mode()
    def __call__(self, images):
        n, c, h, w = images.shape
        z = images.reshape(-1, 1, h, w)
        mask = checker(z)
        context, mid, span, _, sign = polytope(z, mask)
        cdf = self.net(context).softmax(1).cumsum(1).permute(0, 2, 3, 1).contiguous()
        # A common rank for red, green and blue avoids independent color jitter.
        rank = self.u.expand(len(z), -1, -1, -1).contiguous()
        y = torch.searchsorted(cdf, rank).clamp_max(A["levels"]-1).float() / (A["levels"]-1)
        y = y.permute(0, 3, 1, 2)
        levels = (span * A["grid"]).round().clamp_min(1)
        step = ((y*levels).round()/levels-.5) * span * mask
        p = (mid[:, None] + step[:, :, None]*sign[:, None]).clamp(0., 1.)
        v = F.pixel_shuffle(p.flatten(0, 1), 2).view(n, c, A["draws"], h, w)
        return v.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def test(self, x):
        images = torch.from_numpy(x[:8]).to(DEVICE)
        v = self(images)
        torch.testing.assert_close(v[:1], self(images[:1]), atol=2.e-6, rtol=0.)
        if images.size(1) == 1:
            original = proj_draws(images, self.net, self.u)[0]
            torch.testing.assert_close(v, original, atol=0., rtol=0.)
        delta = v - images[:, None]
        for axis in (-1, -2):
            pair = delta.unfold(axis, 2, 2)
            torch.testing.assert_close(pair.sum(-1), torch.zeros_like(pair[..., 0]), atol=2.e-7, rtol=0.)
        check(v.min() >= 0 and v.max() <= 1 and delta.abs().max() > 0, "draws")
        return dict(draws=hash_array(self.u.cpu().numpy()), rms=delta.square().mean().sqrt().item())


def get(src):
    ds = src.ds
    if ds == "mstar":
        sha = digest(saved(A["seed"], "proj"))
        check(sha == A["weights_mstar"], "r071 sampler")
        return Sampler(ds, learned(A["seed"], "proj")), sha
    root = OUT / ds
    meta = read(root / "sampler.json")
    check(meta["source"] == src.identity and meta["code"] == signature(), "training metadata")
    check(meta["sha"] == digest(root / "sampler.pt"), "RGB sampler")
    net = predictor("proj")
    net.load_state_dict(torch.load(root / "sampler.pt", map_location="cpu", weights_only=True))
    return Sampler(ds, net.eval().requires_grad_(False).to(DEVICE)), meta["sha"]


def train(src):
    ds = src.ds
    root = OUT / ds
    root.mkdir(exist_ok=True, parents=True)
    if ds != "mstar" and not (root / "sampler.json").exists():
        old.setup(T["seed"])
        x, dev = [torch.from_numpy(src.images(k)[0]).to(DEVICE) for k in ("sampler", "dev")]
        net = predictor("proj").to(DEVICE).train()
        opt = torch.optim.AdamW(net.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["steps"], T["min_lr"])
        start = time.perf_counter()
        loss, trace = [], []
        for j in range(T["steps"]):
            with paced(src.pace):
                idx = torch.randint(len(x), (T["batch"],), device=DEVICE)
                val = objective(net, x[idx], int(torch.randint(2, ()).item()))
                opt.zero_grad(set_to_none=True)
                val.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), T["grad_clip"], error_if_nonfinite=True)
                opt.step()
                sch.step()
                loss.append(val.detach().item())
            if (j+1) % 100 == 0:
                trace.append(dict(step=j+1, loss=float(np.mean(loss[-100:]))))
                print(ds, trace[-1], flush=True)
        with torch.inference_mode():
            nll = np.mean([objective(net.eval(), part, 0).item() for part in dev.split(T["batch"])])
        torch.save(net.state_dict(), root / "sampler.pt")
        write(root / "sampler.json", dict(source=src.identity, code=signature(), sha=digest(root / "sampler.pt"),
              trace=trace, dev=nll, uniform=float(np.log(A["levels"])), time=time.perf_counter()-start,
              parameters=sum(p.numel() for p in net.parameters()), peak=src.pace.maximum))
    sampler, sha = get(src)
    print(ds, "verified", sha, sampler.test(src.images("dev")[0]), flush=True)


if __name__ == "__main__":
    setup()
    for dataset in sys.argv[1:] or DATASETS:
        train(Source(dataset))
