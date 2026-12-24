"""Extract features from the existing frozen data. No new attacks or backbone training."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = HERE / "protocol.yaml"
OPT = yaml.safe_load(CONFIG.read_text("utf8"))
DEST = ROOT / OPT["output"]
NAME = OPT["model"]
sys.path.insert(0, str(ROOT / OPT["protocol"]))
from common import (OUT, CFG, DATA, PLAN, BIND, SUP, P, CONFIG as PRIOR, read_json,
                    require, sha, split)
from evaluate import inputs
from prepare import read_images, supplement
from stress_inputs import R, parse_chip
from advdetect.models.mstar import MstarResNet18


def archive():
    ev, _, info, ids, roles, ok, success = inputs(NAME)
    spec = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf8"))
    item = spec["models"][NAME]
    cfg = read_json(ROOT / item["benchmark"] / item["stage"] / "evaluation_config.json")
    binding = read_json(ROOT / spec["output_dir"] / f"{NAME}_binding.json")
    ck = ROOT / cfg["checkpoint"]
    require(sha(ck) == PLAN["models"][NAME]["checkpoint"] == BIND["files"][str(ck)], ck)
    require(OPT["alpha"] == CFG["alpha"] and OPT["batch"] == P["batch"], "protocol")
    require(set(roles) == {"normal", *OPT["conditions"]}, "conditions")
    for tag in P["supplementary"]:
        with np.load(SUP.parent / NAME / f"{tag}_scores.npz") as x:
            success[roles[tag]] &= x["predictions"] != ev["label"][ids[roles[tag]]]
    folds = np.full(len(ok), -1)
    for i, part in enumerate(split(ev["scene"])):
        folds[part] = i
    require((folds >= 0).all(), "folds")
    ext = read_json(OUT / "unseen_serials.json")
    by_scene = dict(zip(ev["scene"], folds))
    require(all(by_scene[r["scene"]] == r["fold"] for r in ext), "serial folds")
    context = dict(ids=np.r_[ids, np.arange(len(ext))],
                   fold=np.r_[folds[ids], [r["fold"] for r in ext]],
                   label=np.r_[ev["label"][ids], [r["idx"] for r in ext]],
                   scene=np.r_[ev["scene"][ids], [r["scene"] for r in ext]],
                   success=np.r_[success, np.zeros(len(ext), bool)],
                   pred=np.r_[info["order"][:, 0], np.load(OUT / "controls" / NAME / "external.npz")["pred"]])
    roles["external"] = slice(len(ids),len(context["ids"]))
    return ck, cfg, binding, ev, ext, roles, context


def batches(cfg, binding, ev, ext, roles):
    normal = read_images()[-1]
    for tag in roles:
        if tag == "normal":
            a = normal
        elif tag == "external":
            manifest = read_json(DATA / "conversion_manifest.json")
            chips = []
            for r in ext:
                path = ROOT / R["root"] / r["group"] / "raw/test" / r["file"]
                require(sha(path) == r["digest"], path)
                chips.append(parse_chip(path, manifest))
            a = np.stack(chips).astype("float32")[:, None] / 255
        elif tag in P["supplementary"]:
            a = supplement(NAME, tag, ev, normal)
        else:
            path = next(p for base in cfg["archives"]
                        if (p := ROOT / base / NAME / tag / "adv_images.npy").exists())
            require(sha(path) == binding["cache_sha256"][tag], path)
            a = np.load(path)
        require(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, tag)
        yield tag, a


def groups(x, b):
    return F.pixel_unshuffle(x, b).permute(0, 2, 3, 1).contiguous()


def restore(v, b):
    return F.pixel_shuffle(v.permute(0, 3, 1, 2).contiguous(), b)


def comparisons(x, rng):
    # Reuse each row's random draws on its paired clean/attacked images.
    opt = OPT["shuffle"]
    b, k = opt["block"], opt["repeats"]
    filt = x.new_tensor(opt["kernel"])
    filt = filt / filt.sum()
    kernel = torch.outer(filt, filt)[None, None]
    def smooth(a):
        return F.conv2d(F.pad(a, [len(filt)//2]*4, mode="reflect"), kernel)
    base = smooth(x)
    residual = groups(x - base, b)
    level = groups(base, b)
    var = groups((smooth(base.square()) - smooth(base).square()).clamp_min(0), b)
    # Within each tile sort first by brightness and then by local variance within quartile.
    order = level.argsort(-1)
    width = b*b // opt["brightness_bins"]
    size = width // opt["variation_bins"]
    local = var.gather(-1, order).unflatten(-1, (-1, width)).argsort(-1)
    order = order.unflatten(-1, (-1, width)).gather(-1, local).flatten(-2)
    sorted_r = residual.gather(-1, order).unflatten(-1, (-1, size))
    power = residual.norm(dim=-1, keepdim=True)
    yield base
    for _ in range(k):
        perm = torch.rand(sorted_r.shape, generator=rng, device=x.device).argsort(-1)
        shuffled = sorted_r.gather(-1, perm).flatten(-2)
        moved = torch.zeros_like(residual).scatter_(-1, order, shuffled)
        yield (base + restore(moved, b)).clamp(0, 1)
    for _ in range(k):
        noise = torch.randn(residual.shape, generator=rng, device=x.device)
        noise = noise * (power / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        yield (base + restore(noise, b)).clamp(0, 1)


@torch.inference_mode()
def run():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = OPT["device"]
    ck, cfg, binding, ev, ext, roles, context = archive()
    net = MstarResNet18(torch.load(ck, map_location="cpu", weights_only=True)).eval().to(device)
    meta = dict(model=NAME, checkpoint=str(ck.relative_to(ROOT)), weight=sha(ck),
                original=sha(PRIOR), source=CFG["freeze_hash"], supplement=sha(SUP),
                data=sha(DATA / "conversion_manifest.json"), cache=binding["cache_sha256"],
                config=sha(CONFIG), extraction=sha(Path(__file__)), classes=net.classes,
                external=sha(OUT / "unseen_serials.json"), torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), tags={})
    np.savez(DEST/"identity.npz", **context, w=net.backbone.fc.weight.cpu().numpy(),
             bias=net.backbone.fc.bias.cpu().numpy())
    meta["identity"] = sha(DEST/"identity.npz")
    for tag, a in batches(cfg, binding, ev, ext, roles):
        start = time.monotonic()
        rng = torch.Generator(device=device).manual_seed(OPT["seed"])
        rows = []
        for x in torch.from_numpy(a).split(OPT["batch"]):
            x = x.to(device)
            z, maps = net.forward_with_stages(x)
            h = [F.adaptive_avg_pool2d(m, 1).flatten(1) for m in maps]
            others = torch.stack([net(v) for v in comparisons(x, rng)], dim=1)
            rows.append((z.cpu(), torch.cat(h[:3], 1).cpu(), h[-1].cpu(), others.cpu()))
        data = {k:torch.cat(v).numpy() for k,v in zip(("z","mid","deep","other"),zip(*rows))}
        diff = np.sum(data["z"].argmax(1) != context["pred"][roles[tag]])
        require(diff == 0, (tag, diff))
        path = DEST/f"{tag}.npz"
        np.savez(path, **data)
        seconds = time.monotonic()-start
        meta["tags"][tag] = dict(n=len(a), seconds=seconds, sha=sha(path))
        print(tag, len(a), round(seconds,1), flush=True)
    (DEST/"archive.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    run()
