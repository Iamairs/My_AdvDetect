"""配置、读出位置、旧权重与正常图划分。训练入口不访问评测缓存。"""
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / CFG["output"]
TR, S, A = (CFG[k] for k in ("training", "scoring", "analysis"))
TARGETS = CFG["targets"]
SEEDS = TR["seeds"]
BATCH = TR["batch"]
sys.path.insert(0, str(ROOT / CFG["previous"]))

import ops073 as op
import ordinary073 as h
from ops073 import base as b
from base071 import check, read, write, digest, hash_array, paced, DEV
from fit073 import clean_fit, save_torch, ORIG
from stages071 import pack, unpack, stamp, cutoff
from advdetect.models.mstar import MstarClassifier

for path, value in CFG["bind"].items():
    check(digest(ROOT / path) == value, path)
check(b.INFO["digest"] == CFG["dataset_sha"], "manifest")
check(op.T["steps"][h.PARENT] == TR["steps"] and op.T["batch"] == BATCH, "H recipe")
check(S["conditions"] == b.E["conditions"] and S["controls"] == b.E["controls"], "historical groups")
check(op.T["seed"] == SEEDS[0] and op.T["repeat_seed"] == SEEDS[1], "seeds")


def signatures(*names):
    return {n: digest(HERE / n) for n in ("protocol.yaml", "base074.py", *names)}


def data():
    d = b.source_data()
    check(d.P["fold_seed"] == S["fold_seed"], "scene split")
    return d


def classifier(name):
    spec = TARGETS[name]
    path = ROOT / spec["checkpoint"]
    check(digest(path) == spec["sha"], name)
    if name == "resnet18":
        net = b.checked_model()
        check(spec["sha"] == b.INFO["weight"], name)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        net = MstarClassifier(payload).eval().requires_grad_(False).to(DEV)
    check(net.classes == b.INFO["classes"] and net.architecture == spec["architecture"], name)
    check(not net.training and all(not p.requires_grad for p in net.parameters()), name)
    return net


class Readout:
    """训练时只算到有符号特征。预测仍走原始分类路径。"""

    def __init__(self, target, net):
        self.target, self.net = target, net
        if target == "vgg19":
            self.prefix = net.backbone.features[:35]
            self.last = net.backbone.features[35:]
            check(self.prefix[-1] is net.backbone.get_submodule(TARGETS[target]["read"]), target)
            check(isinstance(self.last[0], torch.nn.ReLU), "position")

    def __call__(self, x, logits=True):
        if self.target == "resnet18":
            v, _, z = op.tail(self.net, op.trunk(self.net, x))
            return (v, z) if logits else v
        v = self.prefix(self.net.normalize(x))
        check(list(v.shape[1:]) == TARGETS[self.target]["size"], "Conv5_4")
        signed = v.mean((-2, -1))  # 必须在 VGG 的原位 ReLU 之前
        if not logits:
            return signed
        m = self.net.backbone
        return signed, m.classifier(m.avgpool(self.last(v)).flatten(1))

    @torch.inference_mode()
    def verify(self, x):
        bank = []
        if self.target == "vgg19":
            mod = self.net.backbone.get_submodule(TARGETS[self.target]["read"])
            hook = mod.register_forward_hook(lambda m, a, out: bank.append(out.clone()))
        else:
            mod = self.net.backbone.layer4[1].relu
            hook = mod.register_forward_pre_hook(lambda m, a: bank.append(a[0].clone()))
        try:
            pred = self.net(x)
        finally:
            hook.remove()
        v, z = self(x)
        check(list(bank[-1].shape[1:]) == TARGETS[self.target]["size"], "feature shape")
        torch.testing.assert_close(z, pred)
        torch.testing.assert_close(v, bank[-1].mean((-2, -1)))
        # VGG19 的少数正值可能在池化后完全被负值抵消。
        check(bank[-1].min() < 0 < bank[-1].max() and v.min() < 0, "lost signs")
        return {"max_logit_error": (z-pred).abs().max().item(), "mean": self.net.input_mean.item(),
                "std": self.net.input_std.item(), "map": list(bank[-1].shape[1:])}


def path_for(seed, key):
    check(key in TR["variants"] and seed in SEEDS, (seed, key))
    if key == "resnet18":
        return h.files(seed)[0]
    return OUT / "training" / str(seed) / (key + ".pt")


def load_probe(seed, key):
    if key == "fixed":
        return None
    path = path_for(seed, key)
    sha = TR["archived"][seed] if key == "resnet18" else read(path.with_suffix(".json"))["sha"]
    check(digest(path) == sha, (seed, key, "weight"))
    model = op.BlindCentre()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    check(sum(p.numel() for p in model.parameters()) == TR["parameters"], "parameter count")
    return model.eval().requires_grad_(False).to(DEV)


def normal_layout(d):
    scene = np.array([r["parent_scene"] for r in d.records()["normal"]])
    groups = np.random.default_rng(S["fold_seed"]).permutation(np.unique(scene))
    split = np.array_split(groups, 3)
    lookup = {s: k for k, row in enumerate(split) for s in row}
    fold = np.array([lookup[s] for s in scene])
    check(np.bincount(fold).tolist() == S["fold_n"], "fold sizes")
    ids = b.split(d)
    check(np.array_equal(np.sort(np.r_[ids["cal"], ids["normal"]]), np.flatnonzero(fold == 0)), "pilot")
    check(not set(scene[ids["cal"]]) & set(scene[ids["normal"]]), "pilot leakage")
    return dict(ids=np.arange(len(scene)), scene=scene, fold=fold, label=d.labels("normal"))
