"""Export the r087 within-class Mahalanobis control with no compression module."""
from typing import List

import yaml

from common87 import OUT, HERE, base, np, torch, nn, read, write, digest, check, calibrate, save
import within87 as exp
from local87 import local, gpu
from pack86 import Measure, CFG as GRID
from torch import Tensor

V = yaml.safe_load((HERE / "validation.yaml").read_text(encoding="utf-8"))
FOLDER = OUT / V["output"]
J = exp.NAMES.index(V["method"])


class DeepDistance(nn.Module):
    """One normal-only conditional sampler, a frozen classifier and a tied precision matrix."""
    sample = Measure.sample

    def __init__(self, model, p):
        super().__init__()
        self.resnet = model.classifier.backbone
        self.sampler = model.sampler
        self.grid = GRID["grid"]
        self.chunk = local.C["view_batch"]
        self.register_buffer("input_mean", model.classifier.input_mean)
        self.register_buffer("input_std", model.classifier.input_std)
        self.register_buffer("means", gpu(p["means"]))
        self.register_buffer("std", gpu(p["sd"]))
        self.register_buffer("precision", gpu(p["precision"]))
        self.register_buffer("draws", model.draws)
        i = torch.arange(GRID["chip_size"] // 2, device=local.DEVICE)
        self.register_buffer("active", ((i[:, None]+i) % 2 == 0)[None, None])
        self.register_buffer("sign", gpu([1, -1, -1, 1])[None, :, None, None])

    def forward(self, x: Tensor):
        views = torch.cat([x[:, None], self.sample(x)], 1)
        feats = torch.jit.annotate(List[Tensor], [])
        labels = torch.jit.annotate(List[Tensor], [])
        r = self.resnet
        for part in torch.split(views.flatten(0, 1), self.chunk):
            z = r.maxpool(r.relu(r.bn1(r.conv1((part - self.input_mean) / self.input_std))))
            b = r.layer4(r.layer3(r.layer2(r.layer1(z))))
            feats.append(b.mean((-1, -2)))
            labels.append(r.fc(r.avgpool(b).flatten(1)).argmax(1))
        y = torch.cat(labels)
        a = ((torch.cat(feats) - self.means[y]) / self.std).reshape(len(x), views.size(1), -1)
        delta = a[:, 0] - a[:, 1:].mean(1)
        score = ((delta @ self.precision) * delta).mean(1)
        return score, y.reshape(len(x), views.size(1))


def binding():
    return dict(ref=digest(exp.DEST / "lock.json"), code=digest(HERE / "pack87.py"),
                settings=digest(HERE / "validation.yaml"), sampler=digest(local.HERE / "pack86.py"))


def load_module(path):
    with path.open("rb") as f:
        return torch.jit.load(f, map_location=local.DEVICE).eval()


def load():
    local.prior.setup(local.A["seed"])
    record = read(FOLDER / "lock.json")
    check(record["binding"] == binding() and record["sha"] == digest(FOLDER / "detector.pt")
          and record["cal"] == digest(FOLDER / "cal17.npz"), "compact model")
    return load_module(FOLDER / "detector.pt"), record["cut"]


def run(model, x, pace):
    local.prior.validate(x)
    parts = []
    for batch in torch.from_numpy(x).split(local.C["batch"]):
        with local.prior.paced(pace), torch.inference_mode(), torch.jit.optimized_execution(False):
            score, views = model(batch.to(local.DEVICE))
            parts.append((score.cpu().numpy(), views.cpu().numpy()))
    return dict(score=np.concatenate([s for s, v in parts]), views=np.concatenate([v for s, v in parts]))


def compare(out, raw, cut):
    np.testing.assert_array_equal(out["views"], raw["views"])
    expected, actual = raw["values"][:, J], out["score"]
    np.testing.assert_allclose(actual, expected, rtol=V["relative_tolerance"], atol=V["absolute_tolerance"])
    np.testing.assert_array_equal(actual > cut, expected > cut)
    return float(np.max(np.abs(actual / expected - 1)))


def main():
    if (FOLDER / "lock.json").exists():
        print("verified", load()[1])
        return
    original, cuts = exp.prepare()
    d = local.prior.source_data()
    p = exp.DEST / "params.npz"
    with np.load(p, allow_pickle=False) as par:
        net = DeepDistance(original, par).eval()
        check(np.linalg.eigvalsh(par["precision"]).min() > 0, "precision not positive")
        torch.testing.assert_close(net.precision, net.precision.T)
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / "detector.pt"
    path.write_bytes(torch.jit.script(net).save_to_buffer())
    out = run(load_module(path), d.clean("cal17"), d.Pace())
    with np.load(exp.DEST / "cal17.npz", allow_pickle=False) as ref:
        delta = compare(out, ref, cuts[J])
    check(np.sum(out["score"] > cuts[J]) == 19, "calibration count")
    np.testing.assert_allclose(calibrate(out["score"]), cuts[J], rtol=V["relative_tolerance"])
    np.savez_compressed(FOLDER / "cal17.npz", **out)
    write(FOLDER / "lock.json", dict(binding=binding(), sha=digest(path), cal=digest(FOLDER / "cal17.npz"),
        cut=float(cuts[J]), classes=original.classifier.classes, side=GRID["chip_size"], grid=GRID["grid"],
        cal_max_relative=delta, method=V["method"], model=base.archive.P["weight_sha"],
        data=base.archive.P["manifest_sha"], sampler=local.A["sha"]))
    print("verified", load()[1], "cal delta", delta, flush=True)


if __name__ == "__main__":
    main()
