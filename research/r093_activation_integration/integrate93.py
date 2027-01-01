"""Preserve classifier weights and image. Replace only the block rectifiers in the probe."""
import os
import sys
from pathlib import Path

import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
sys.path.insert(0, str(HERE.parent / "r091_feature_dynamics"))
import inputs91 as prior
from inputs91 import (np, torch, check, read, write, save, digest, calibrate, flow, FIELDS,
                      old, load_scores, archive)
from base057 import checked_model, paced, validate, hash_array, load_group
from evaluate82 import transfer, transfer_manifest

DEVICE, N = P["device"], P["steps"]
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def signature():
    return {str(z.relative_to(ROOT)): digest(z) for z in
            (HERE/"protocol.yaml", HERE/"integrate93.py", HERE/"run93.py",
             prior.HERE/"inputs91.py", prior.HERE/"report91.py")}


def normal(d, tag, inv):
    x = d.clean(tag)
    check(hash_array(x) == inv["groups"][tag]["pixels"], tag)
    row = archive.load(tag, inv)
    np.testing.assert_array_equal(row["label"], d.labels(tag))
    np.testing.assert_array_equal(row["scene"], [r["parent_scene"] for r in d.records()[tag]])
    return x, row


def evaluation_inputs(d):
    check(digest(prior.OUT/"evaluation.json") == P["reference"], "r091 evaluation")
    _, data = load_scores(prior.OUT)
    clean = d.clean("normal")
    manifest = transfer_manifest(d)
    for tag, rows in data.items():
        if "__" in tag:
            src, key = tag.split("__")
            meta, means, _ = transfer(src, key, d, clean, manifest)
            for field in FIELDS:
                np.testing.assert_array_equal(rows[field], meta[field])
            ix = {v: i for i, v in enumerate(d.subset(src, key)["ids"])}
            x = d.cached(src, key, clean)[[ix[j] for j in rows["ids"]]]
            np.testing.assert_allclose(old.blocks(x), means, atol=2e-7)
        else:
            if tag == "normal":
                raw = clean
                inv = archive.inventory()
                check(hash_array(clean) == inv["groups"][tag]["pixels"], tag)
                meta = archive.load(tag, inv, evaluation=True)
            else:
                raw, meta = load_group(d, clean, tag)
            loc = {v: i for i, v in enumerate(meta["ids"])}
            index = [loc[j] for j in rows["ids"]]
            for field in FIELDS:
                np.testing.assert_array_equal(rows[field], meta[field][index])
            x = raw[index]
        validate(x)
        yield tag, x, rows


def pulse(x, theta, previous):
    total = x + previous
    emitted = torch.floor(total / theta).clamp_min_(0.) * theta
    return emitted, total - emitted


class Circuit:
    def __init__(self, params=None):
        self.classifier = checked_model()
        self.net = self.classifier.backbone
        self.blocks = [block for level in (self.net.layer1, self.net.layer2,
                                           self.net.layer3, self.net.layer4) for block in level]
        check(len(self.blocks) == 8, "ResNet18")
        if params:
            p = {k: torch.as_tensor(v, dtype=torch.float32, device=DEVICE) for k, v in params.items()}
            self.theta = [p[f"theta_{i}"].reshape(1, -1, 1, 1) for i in range(16)]
            self.sd, self.means, self.precision = p["sd"], p["means"], p["precision"]
            self.signed_mu, self.signed_sd = p["signed_mu"], p["signed_sd"]
            self.signed_means, self.signed_inv = p["signed_means"], p["signed_inv"]

    def stem(self, x):
        n = self.net
        return n.maxpool(n.relu(n.bn1(n.conv1(self.classifier.normalize(x)))))

    def path(self, stem, mode, states=None, t=None, stats=None):
        def activate(j, y):
            if mode == "dynamic":
                response, states[j] = pulse(y, self.theta[j], states[j])
                return response
            if mode == "static":
                step = self.theta[j]/t
                return pulse(y, step, P["initial_fraction"]*step)[0]
            if stats is not None:
                stats[j][0] += y.relu().square().sum((0, 2, 3), dtype=torch.float64)
                stats[j][1] += (y > 0).sum((0, 2, 3))
            return y.relu()

        y = stem
        for i, block in enumerate(self.blocks):
            skip = y if block.downsample is None else block.downsample(y)
            h = activate(2*i, block.bn1(block.conv1(y)))
            signed = block.bn2(block.conv2(h)) + skip
            y = activate(2*i+1, signed)
        return self.net.avgpool(y).flatten(1), signed.mean((-1, -2))

    @torch.inference_mode()
    def fit_scales(self, images, pace):
        stats = [[0., 0] for _ in range(16)]
        for x in torch.from_numpy(images).split(P["batch"]):
            with paced(pace):
                self.path(self.stem(x.to(DEVICE)), "full", stats=stats)
        out, inactive = {}, []
        for i, (energy, count) in enumerate(stats):
            value = torch.where(count > 0, energy/count.clamp_min(1), energy.sum()/count.sum())
            out[f"theta_{i}"] = (P["threshold_rms"] * value.sqrt()).cpu().numpy()
            inactive.append(int((count == 0).sum()))
            check(out[f"theta_{i}"].min() > 0, "invalid threshold")
        return out, inactive

    @torch.inference_mode()
    def batch(self, x):
        base = self.stem(x)
        original, signed = self.path(base, "full")
        z = self.net.fc(original)
        winner = z.argmax(1)
        centered = (signed - self.signed_mu) / self.signed_sd - self.signed_means[winner]
        scores = dict(md_signed=((centered @ self.signed_inv)*centered).sum(1))
        predictions, static_pred = [], []

        def measure(h, t, prefix):
            y = self.net.fc(h)
            top = y.argmax(1)
            raw = h-original
            fixed = raw / self.sd
            changed = fixed + (self.means[winner]-self.means[top])
            scores[(prefix or "rate_")+f"{t:02}"] = raw.square().mean(1)
            for name, d in (("held", fixed), ("center", changed)):
                scores[prefix+name+f"_{t:02}"] = ((d @ self.precision)*d).mean(1)
            scores[prefix+"logit_"+f"{t:02}"] = (y-z).square().mean(1)
            return top

        states = [P["initial_fraction"] * a for a in self.theta]
        total = torch.zeros_like(original)
        for t in range(1, N+1):
            h, _ = self.path(base, "dynamic", states)
            total += h
            predictions.append(measure(total / t, t, ""))
            if t in P["static"]:
                other = self.path(base, "static", t=t)[0]
                if t == 1:
                    torch.testing.assert_close(h, other, rtol=0., atol=0.)
                static_pred.append(measure(other, t, "static_"))
        values = torch.stack(list(scores.values()), dim=1)
        return list(scores), dict(values=values, rate_pred=torch.stack(predictions, dim=1),
                                  static_pred=torch.stack(static_pred, dim=1), original_pred=winner)

    def run(self, images, pace):
        validate(images)
        parts = []
        for x in torch.from_numpy(images).split(P["batch"]):
            with paced(pace):
                names, r = self.batch(x.to(DEVICE))
                parts.append({k: v.cpu().numpy() for k, v in r.items()})
        arrays = {k: np.concatenate([row[k] for row in parts]) for k in parts[0]}
        check(np.isfinite(arrays["values"]).all(), "invalid activation")
        return names, arrays
