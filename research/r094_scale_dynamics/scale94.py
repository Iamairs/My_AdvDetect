"""Channelwise forecasting along a discrete Gaussian scale space, coarse to fine."""
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"r093_activation_integration"))
import integrate93 as inputs
from integrate93 import (np, torch, old, archive, flow, prior, read, write, check, digest,
                         paced, normal, save, load_scores, validate, hash_array, FIELDS, calibrate)
from torch import nn

P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT/P["output"]
T, G, DEVICE = P["train"], P["geometry"], P["device"]
N = G["steps"]
check(G["feature"] == "signed" and P["identity"] == inputs.P["reference"], "feature source")


def signature(include_train=False):
    deps = [HERE/"protocol.yaml", HERE/"scale94.py", inputs.HERE/"integrate93.py",
            prior.HERE/"inputs91.py", prior.HERE/"report91.py"]
    if include_train:
        deps += [HERE/"fit94.py", HERE/"run94.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in deps}


def kernels(n, levels, sigma):
    # Discrete Neumann Laplacian for a line, not a periodic image.
    a = np.diff(np.eye(n), axis=0)
    lap = a.T @ a
    eigen, vectors = np.linalg.eigh(lap)
    def heat(t):
        k = (vectors * np.exp(-0.5*t*eigen)) @ vectors.T
        np.testing.assert_allclose(k.sum(1), 1., atol=1.e-12)
        check(k.min() > -1.e-12, "heat kernel")
        return k.clip(0., 1.)
    matrices = np.array([heat((1-i/levels)*sigma**2) for i in range(levels)])
    np.testing.assert_allclose(np.linalg.matrix_power(matrices[-1], levels), matrices[0], atol=1.e-12)
    return matrices


class Observe:
    def __init__(self):
        self.net = inputs.Circuit()
        k = kernels(G["extent"], N, G["max_sigma"])
        self.mats = torch.tensor(k, dtype=torch.float32, device=DEVICE)

    @torch.inference_mode()
    def batch(self, x):
        xs, labels = [], []
        for t in range(N+1):
            if t == N:
                y = x
            else:
                k = self.mats[t]
                y = (k @ x @ k.T).clamp(0., 1.)
            deep, signed = self.net.path(self.net.stem(y), "full")
            xs.append(signed)
            labels.append(self.net.net.fc(deep).argmax(1))
        return dict(trajectory=torch.stack(xs, 1).cpu().numpy(),
                    choices=torch.stack(labels, 1).cpu().numpy())

    def collect(self, x, pace):
        validate(x)
        batches = []
        for images in torch.from_numpy(x).split(P["batch"]):
            with paced(pace):
                batches.append(self.batch(images.to(DEVICE)))
        return {k: np.concatenate([v[k] for v in batches]) for k in batches[0]}


def capture():
    check(not (OUT/"observations.json").exists(), "already observed")
    OUT.mkdir(parents=True, exist_ok=True)
    observe = Observe()
    d, inv = old.reader(), archive.inventory()
    pace = d.Pace()
    records, scenes = {}, set()
    # Reproduce the scale choice using clean development examples, never test images.
    dev_x, dev_meta = normal(d, "dev", inv)
    saved = observe.mats
    probe = kernels(G["extent"], N, G["pilot_sigma"])
    observe.mats = torch.tensor(probe, dtype=torch.float32, device=DEVICE)
    test = observe.collect(dev_x, pace)["choices"]
    np.testing.assert_array_equal(test[:, -1], dev_meta["pred"])
    rates = (test == test[:, -1:]).mean(0)
    i = np.flatnonzero(rates >= G["development_agreement"])[0]
    np.testing.assert_allclose(G["max_sigma"], G["pilot_sigma"] * np.sqrt(1-i/N))
    observe.mats = saved
    print("coarse dev", np.round(rates, 4), "level", i)
    for tag in ("fit", "dev", "cal17"):
        x, meta = normal(d, tag, inv)
        check(not set(meta["scene"]) & scenes, "source overlap")
        scenes.update(meta["scene"])
        arrays = observe.collect(x, pace)
        np.testing.assert_array_equal(arrays["choices"][:, -1], meta["pred"])
        agrees = (arrays["choices"] == meta["pred"][:, None]).mean(0)
        print(tag, len(x), "agreement", np.round(agrees, 3))
        path = OUT/(tag+"_normal.npz")
        np.savez_compressed(path, **arrays)
        records[tag] = dict(n=len(x), sha=digest(path), inputs=hash_array(x), agreement=agrees.tolist())
    write(OUT/"observations.json", dict(code=signature(), pilot_dev=rates.tolist(), sets=records, torch=str(torch.__version__),
          weight=archive.P["weight_sha"], device=torch.cuda.get_device_name()))


def load_normal():
    log = read(OUT/"observations.json")
    check(signature() == log["code"], "observations")
    data = {}
    for k, row in log["sets"].items():
        path = OUT/(k+"_normal.npz")
        check(digest(path) == row["sha"], k)
        with np.load(path, allow_pickle=False) as q:
            data[k] = dict(q)
    return data


class Predict(nn.Module):
    """The state and prediction for each channel are causal. No look-ahead."""
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(2, T["hidden"], batch_first=True)
        self.head = nn.Linear(T["hidden"], 1)

    def forward(self, x, reset=False):
        b, n, c = x.shape
        prior = x[:, :-1, :].transpose(1, 2).reshape(b*c, n-1)
        times = torch.arange(1, n, device=x.device, dtype=x.dtype).expand(b*c, -1) / N
        inputs = torch.stack([prior, times], dim=-1)
        if reset:
            inputs = inputs.reshape(-1, 1, 2)
        y = self.head(self.cell(inputs)[0]).reshape(b, c, n-1).transpose(1, 2)
        return torch.cat([torch.zeros_like(x[:, :1]), y], 1)


def normalize(obs, par):
    return (np.diff(obs["trajectory"].astype(float), axis=1) - par["mean"]) / par["scale"]


def prepare(obs):
    x = np.diff(obs["trajectory"].astype(float), axis=1)
    check(x.shape[1:] == (N, T["channels"]), "dimensions")
    par = dict(mean=x.mean(0), scale=x.std(0).clip(T["std_floor"]))
    y = normalize(obs, par)
    # Shared per-step slopes; the standardized increments already have mean zero.
    prev = y[:, :-1]
    par["slope"] = (prev*y[:, 1:]).sum((0, 2))/np.square(prev).sum((0, 2))
    _, ref, _ = flow.trained()
    par.update({k: ref[k] for k in ("signed_mu", "signed_sd", "signed_means", "signed_inv")})
    return par


@torch.no_grad()
def errors(net, par, obs):
    u = torch.as_tensor(normalize(obs, par), dtype=torch.float32, device=DEVICE)
    outputs = {}
    for name, reset in (("gru", False), ("reset", True)):
        pred = torch.cat([net(batch, reset) for batch in u.split(T["batch"])])
        outputs[name] = (u-pred).square().mean(2).cpu().numpy().astype(float)
    lag = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], dim=1)
    coeff = torch.as_tensor(np.r_[0., par["slope"]], device=DEVICE, dtype=u.dtype)
    for name, v in (("lag", lag), ("affine", lag*coeff[None, :, None]), ("no_history", 0.)):
        outputs[name] = (u-v).square().mean(2).cpu().numpy().astype(float)
    return outputs


def score(net, par, obs):
    steps = errors(net, par, obs)
    out = {}
    for key, vals in steps.items():
        v = vals / par["dev_"+key]
        out[key] = v.cumsum(1) / np.arange(1, N+1)
        if key in ("no_history", "gru"):
            out["last_only" if key == "no_history" else "last_error"] = v
    w = (obs["trajectory"].astype(float) - par["signed_mu"]) / par["signed_sd"]
    c = par["signed_means"][obs["choices"]]
    def md(a):
        return np.sum((a @ par["signed_inv"])*a, axis=-1)
    delta = w[:, 1:] - w[:, :1]
    out["chord"] = np.square(delta).mean(2)
    out["chord_md"] = md(delta)
    out["changing_class"] = md(delta + c[:, :1] - c[:, 1:])
    table = dict(md_signed=md(w[:, -1] - c[:, -1]))
    for name, values in out.items():
        for i, y in enumerate(values.T, 1):
            table[f"{name}_{i:02}"] = y
    data = np.stack(list(table.values()), axis=1)
    check(np.isfinite(data).all(), "invalid scores")
    return list(table), data


if __name__ == "__main__":
    capture()
