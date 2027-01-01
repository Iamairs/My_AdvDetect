"""Small independent checks on dev images. No adversarial examples are used here."""
from pathlib import Path
import sys
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
for name in ("r092_recurrent_sparse", "r093_activation_integration", "r094_scale_dynamics",
             "r095_gate_propagation"):
    sys.path.insert(0, str(HERE.parent/name))

import run91
import sparse92
import run93
import scale94
import run94
import gate95
import run95
from inputs91 import flow, old, np, torch, write, check, read
from compare91 import TARGET


def compare(x, y, cols, lock):
    check(cols == lock["methods"], "score identity")
    delta = np.abs(x-y)
    flips = ((x > lock["cuts"]) != (y > lock["cuts"])).sum(0)
    return dict(components=len(cols), n=len(x), max_absolute=float(delta.max()),
                max_relative=float((delta/(np.abs(y)+1.e-10)).max()), changed=int(flips.sum()),
                flipped={k: int(v) for k, v in zip(cols, flips) if v})


def test91(dev):
    models = run91.setup()
    view = lambda s: {k: dev[k][s] for k in ("early", "deep", "signed", "c3")}
    names, together = run91.score(models, view(slice(6)))
    separate = np.vstack([run91.score(models, view([i]))[1] for i in range(6)])
    np.testing.assert_allclose(together, separate, rtol=1.e-9, atol=1.e-9)
    net, par = models[0]
    h = torch.as_tensor(dev["deep"][:6], dtype=torch.float64)
    c = torch.as_tensor(dev["c3"][:6], dtype=torch.float64)
    z = (h - par["deep_mean"])/par["deep_sd"]
    target = (c - par["c3_mean"])/par["c3_sd"]
    new = z.detach().clone()
    for i in range(1, run91.N+1):
        current = new.detach().requires_grad_(True)
        objective = .5*(net(current)-target).square().sum()
        grad, = torch.autograd.grad(objective, current)
        new = torch.maximum(current.detach()-grad*par["step"], z-h/par["deep_sd"])
        for name, val in [("pc_shift", run91.mse(new-z)), ("pc", run91.mse(net(new)-target))]:
            np.testing.assert_allclose(val.detach().numpy(), together[:, names.index(f"{name}_{i:02}")],
                                       rtol=1.e-10, atol=1.e-12)
    return compare(together, separate, names, run91.verify())


def test92(dev):
    net, par, _ = sparse92.fitted()
    def measure(s):
        return sparse92.score(net, par, dev["signed"][s], dev["deep"][s])[:2]
    cols, a = measure(slice(6))
    b = np.vstack([measure([i])[1] for i in range(6)])
    np.testing.assert_allclose(a, b, atol=1.e-9)
    return compare(a, b, cols, read(sparse92.OUT/"lock.json"))


def test93(x):
    net, lock = run93.frozen()
    cols, a = net.batch(x)
    sep = [net.batch(t[None])[1] for t in x]
    b = torch.cat([r["values"] for r in sep])
    result = compare(a["values"].cpu().numpy(), b.cpu().numpy(), cols, lock)
    result["class_differences"] = int((a["rate_pred"] != torch.cat([r["rate_pred"] for r in sep])).sum())
    return result


def test94(x):
    lock, net, par = run94.frozen()
    lens = scale94.Observe()
    obs = lens.batch(x)
    cols, a = scale94.score(net, par, obs)
    b = np.vstack([scale94.score(net, par, lens.batch(t[None]))[1] for t in x])
    u = torch.tensor(scale94.normalize(obs, par), dtype=x.dtype, device=x.device)
    for j in range(1, scale94.N):
        alt = u.clone()
        alt[:, j:] = 100.
        torch.testing.assert_close(net(u)[:, :j+1], net(alt)[:, :j+1], atol=0., rtol=0.)
    return compare(a, b, cols, lock)


def test95(x):
    lock, par = run95.frozen()
    gates = gate95.Gates()
    amp = lock["amplitude"]
    obs = gates.batch(x, amp)
    cols, a = gate95.score(obs, par)
    b = np.vstack([gate95.score(gates.batch(t[None], amp), par)[1] for t in x])
    result = compare(a, b, cols, lock)
    views = gates.views(x[:1], amp)
    check(float(views.min()) >= 0. and float(views.max()) <= 1., "pixel bounds")
    torch.testing.assert_close(views[1:].mean(0), views[0], atol=1.e-7, rtol=1.e-6)
    # Verify the frozen-gate recurrence independently by differentiation through each full suffix.
    z = gates.circuit.stem(views)
    blocks = gates.circuit.blocks
    max_gap = 0.
    for j in range(len(blocks)+1):
        delta = z[1:].mean(0, keepdim=True) - z[:1]
        def suffix(y):
            for block in blocks[j:]:
                y = block(y)
            return y.mean((2, 3))
        _, v = torch.autograd.functional.jvp(suffix, z[:1], delta)
        expected = obs["cumulative"][:1, j]
        err = np.max(np.abs(v.cpu().numpy()-expected))
        max_gap = max(max_gap, float(err))
        np.testing.assert_allclose(v.cpu().numpy(), expected, atol=1.e-4, rtol=1.e-3)
        if j < len(blocks):
            z = blocks[j](z)
    result["jvp_delta"] = max_gap
    return result


def main():
    dev = flow.normal_sets()[0]["dev"]
    x = torch.from_numpy(old.reader().clean("dev")[:6]).to("cuda")
    records = {}
    for func, arg in [(test91, dev), (test92, dev), (test93, x), (test94, x), (test95, x)]:
        records[func.__name__] = func(arg)
        print(func.__name__, records[func.__name__])
    TARGET.mkdir(parents=True, exist_ok=True)
    write(TARGET/"checks.json", records)


if __name__ == "__main__":
    main()
