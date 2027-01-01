"""Track the bias from each original block in a common final feature space."""
from pathlib import Path
import sys
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "r093_activation_integration"))
import integrate93 as inputs
from integrate93 import (np, torch, FIELDS, check, read, write, digest, save, old, archive,
                         paced, prior, flow, normal, validate, calibrate, load_scores, hash_array)

P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT, D, DEVICE = ROOT/P["output"], P["directions"], P["device"]
K, N = D["pairs"], len(P["stages"])
check(N == 9 and P["reference"] == inputs.P["reference"], "locked scope")


def signature():
    files = [HERE/x for x in ("protocol.yaml", "gate95.py", "run95.py")]
    files += [prior.HERE/"inputs91.py", prior.HERE/"report91.py", inputs.HERE/"integrate93.py"]
    return {str(k.relative_to(ROOT)): digest(k) for k in files}


def linear(x, conv, norm):
    """Apply only the linear part of convolution followed by batch norm."""
    check(not norm.training and conv.bias is None, "affine part")
    scale = norm.weight * (norm.running_var + norm.eps).rsqrt()
    return conv(x) * scale.view(1, -1, 1, 1)


def propagate(h, block, mid, end):
    # [stages, examples, channels, height, width] with original gates shared over stages.
    m, n = h.shape[:2]
    x = h.flatten(0, 1)
    skip = x if block.downsample is None else linear(x, *block.downsample)
    y = linear(x, block.conv1, block.bn1).unflatten(0, (m, n)) * mid
    z = linear(y.flatten(0, 1), block.conv2, block.bn2) + skip
    return z.unflatten(0, (m, n)) * end


class Gates:
    def __init__(self):
        self.circuit = inputs.Circuit()
        self.fc = self.circuit.net.fc
        rng = torch.Generator().manual_seed(D["seed"])
        self.patterns = (2*torch.randint(2, (K, 1, 1, 128, 128), generator=rng)-1).float().to(DEVICE)

    def views(self, x, amp):
        mag = torch.minimum(x, 1.-x).clamp_max(amp/255.)
        delta = self.patterns*mag
        return torch.cat([x[None], x+delta, x-delta], 0).flatten(0, 1)

    @torch.inference_mode()
    def batch(self, x, amp, only_labels=False):
        n, b = len(x), 2*K+1
        z = self.circuit.stem(self.views(x, amp))
        if only_labels:
            deep = self.circuit.path(z, "full")[0]
            return dict(choices=self.fc(deep).argmax(-1).reshape(b, n).T.cpu().numpy())

        def drift(y):
            versions = y.unflatten(0, (b, n))
            return (versions[1:].mean(0) - versions[0])[None]

        bias = drift(z)
        for block in self.circuit.blocks:
            skip = z if block.downsample is None else block.downsample(z)
            mid = block.bn1(block.conv1(z)).relu()
            signed = block.bn2(block.conv2(mid)) + skip
            z = signed.relu()
            carry = propagate(bias, block, mid[:n] > 0, z[:n] > 0)
            bias = torch.cat([carry, drift(z)], 0)
        h = self.circuit.net.avgpool(z).flatten(1).unflatten(0, (b, n))
        full = bias.mean((-2, -1)).transpose(0, 1)
        torch.testing.assert_close(full[:, -1], h[1:].mean(0)-h[0], rtol=1.e-4, atol=3.e-6)
        y = self.fc(h).argmax(-1)
        return dict(choices=y.T.cpu().numpy(), deep=h.transpose(0, 1).cpu().numpy(),
                    signed=signed[:n].mean((-2, -1)).cpu().numpy(), cumulative=full.cpu().numpy())

    def run(self, images, pace, amp, only_labels=False):
        validate(images)
        records = []
        for x in torch.from_numpy(images).split(P["batch"]):
            with paced(pace):
                records.append(self.batch(x.to(DEVICE), amp, only_labels))
        return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


def prepare():
    _, stats, _ = flow.trained()
    return {f"{base}_{s}": stats[f"{base}_{s}"] for base in ("deep", "signed")
            for s in ("mu", "sd", "inv", "means")}


def transform(x, par):
    # Squared Mahalanobis quantities can be computed without the classification head.
    h = x["deep"].astype(float)
    y = x["choices"]
    b = x["cumulative"].astype(float)
    def metric(v, f="deep"):
        q = v / par[f+"_sd"]
        return ((q @ par[f+"_inv"])*q).sum(-1)

    def md(f, feat):
        r = (feat-par[f+"_mu"])/par[f+"_sd"] - par[f+"_means"][y[:, 0]]
        return ((r @ par[f+"_inv"])*r).sum(-1)

    steps = np.diff(b, axis=1, prepend=np.zeros_like(b[:, :1]))
    np.testing.assert_allclose(steps.sum(1), b[:, -1], atol=1.e-10)
    pos, neg = h[:, 1:K+1], h[:, K+1:]
    changed = b[:, -1] / par["deep_sd"] + par["deep_means"][y[:, 0]] - par["deep_means"][y[:, 1:]].mean(1)
    fixed = dict(md_signed=md("signed", x["signed"]), md_deep=md("deep", h[:, 0]),
                 first_pair=metric((pos[:, 0]+neg[:, 0])*.5-h[:, 0]),
                 odd=metric((pos-neg).mean(1)*.5), single_side=metric(pos.mean(1)-h[:, 0]),
                 flip_md=((changed @ par["deep_inv"])*changed).sum(1))
    return metric(steps), metric(b), fixed


def score(obs, par):
    increments, cumulative, fixed = transform(obs, par)
    terms = increments / par["units"]
    out = fixed.copy()
    for name, arr in [("energy", terms.cumsum(1)/np.arange(1, N+1)),
                      ("drift", cumulative), ("term", terms)]:
        for i, v in enumerate(arr.T, 1):
            out[f"{name}_{i:02}"] = v
    out["first_eight"] = terms[:, :-1].mean(1)
    y = np.column_stack(list(out.values()))
    check(np.isfinite(y).all(), "nonfinite")
    np.testing.assert_allclose(y[:, list(out).index("drift_01")]/par["units"][0], out["energy_01"])
    return list(out), y
