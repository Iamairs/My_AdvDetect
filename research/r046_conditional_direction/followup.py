"""Secondary diagnostics fixed before scoring. No refitting and no detector changes."""

import argparse
import time
import numpy as np
import torch
import yaml

from capture import extract, inputs, noise_block, scores_for, seed_for, source, current
from denoise import load_denoiser
from directions import dot, direction, same_pair
from metrics046 import table, score, thresholds, mean
from scoring import S
from study import (DEV, OUT, HERE, P, MODELS, TAGS, Pace, cached, classifier, clean, digest, read,
                   read_pack, require, signatures, store_pack)

EX = yaml.safe_load((HERE / "followup.yaml").read_text("utf-8"))
DIR = OUT / "diagnostics"


def meta(kind, model, role, source_model=None):
    return dict(code=signatures("followup.yaml", "followup.py", "metrics046.py"),
                capture=source(), selection=digest(OUT / "selection.json"),
                kind=kind, model=model, tag=role, source_model=source_model)


def sample(rng, mask, n):
    ids = np.flatnonzero(mask)
    return np.sort(rng.choice(ids, min(len(ids), n), replace=False))


@torch.no_grad()
def measure(den, net, a, x, ids, seed, pace):
    rows = []
    for i in range(0, len(ids), P["batch"]):
        pace()
        sl = slice(i, i + P["batch"])
        normal = torch.from_numpy(a[ids[sl]]).to(DEV)
        b = torch.from_numpy(x[sl]).to(DEV)
        label = net(normal).topk(2, 1).indices
        draws = noise_block(ids[sl], b.shape[1:], S["repeats"], seed)
        pieces = []
        for noise in draws:
            # Fix exactly the same u on the estimated cache image for all terms.
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                d = den(b + den.sigma * noise)
                clean_estimate = den(normal + den.sigma * noise)
            u, _, pair, _ = direction(net, d)
            actual = dot(b - normal, u)
            residual = dot(b - d, u)
            passed = dot(d - clean_estimate, u)
            background = dot(normal - clean_estimate, u)
            pieces.append(dict(actual=actual, residual=residual, passed=passed,
                               background=background, same=same_pair(label, pair),
                               power=dot(b-normal, b-normal)))
        rows.append({k: torch.stack([p[k] for p in pieces], 1).cpu().numpy() for k in pieces[0]})
    result = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    require(np.allclose(result["actual"] - result["passed"] + result["background"],
                        result["residual"], atol=1e-5), "signed decomposition")
    return result


def mechanisms(normal, den, pace):
    cfg = EX["mechanism"]
    rows = []
    for name in cfg["models"]:
        net = classifier(name)
        rng = np.random.default_rng(cfg["seed"])
        for tag in cfg["roles"]:
            path = DIR / "mechanism" / name / (tag + ".npz")
            info = meta("mechanism", name, tag)
            x = scores_for(name, tag)
            if current(path, info):
                d = read_pack(path, info)
            else:
                sel = sample(rng, x["success"] & (x["fold"] == cfg["fold"]), cfg["samples_per_condition"])
                ids = x["ids"][sel]
                b = cached(name, tag, normal)[sel]
                d = measure(den, net, normal, b, ids, seed_for(tag), pace)
                d.update(ids=ids, sel=sel)
                store_pack(path, d, info)
            # Rebatching may produce a different near-tie. Quantify it instead of discarding it.
            r = d["actual"].astype(float)
            retained = r - d["passed"]
            background = d["background"].astype(float)
            raw = x["signed"][d["sel"]]
            error = abs(d["residual"] - raw)
            for label, mask in [("all", np.ones_like(r, dtype=bool)), ("same", d["same"]),
                                ("changed", ~d["same"])]:
                group = dict(model=name, tag=tag, group=label, n=len(d["ids"]), draws=int(mask.sum()))
                if mask.any():
                    delta = r[mask]
                    rem = retained[mask]
                    group.update(
                        median_share=np.median(delta ** 2 / d["power"][mask]),
                        projected_rms=np.mean(delta**2) ** .5, remaining_rms=np.mean(rem**2) ** .5,
                        background_rms=np.mean(background[mask]**2) ** .5,
                        observed_rms=np.mean(d["residual"][mask].astype(float) ** 2) ** .5,
                        retained_slope=np.sum(delta * rem) / np.sum(delta**2),
                        same_sign=np.mean(np.sign(delta) == np.sign(rem)),
                        larger_than_background=np.mean(abs(rem) > abs(background[mask])),
                        max_replay_delta=error[mask].max(), replay_changed=(error[mask] > 1e-4).sum())
                rows.append(group)
            print("projection", name, tag, len(d["ids"]), round(float(error.max()), 6), flush=True)
        del net
    table("mechanism", rows)


def transfer(normal, den, pace):
    rows = []
    for src, target in EX["transfer"]["pairs"]:
        net = classifier(target)
        a = scores_for(target, "normal")
        for tag in EX["transfer"]["roles"]:
            path = DIR / "transfer" / f"{src}_to_{target}" / (tag + ".npz")
            info = meta("transfer", target, tag, src)
            start = time.monotonic()
            b = scores_for(src, tag)
            ids = b["ids"]
            require(np.array_equal(b["label"], a["label"][ids]), "transfer order")
            if current(path, info):
                x = read_pack(path, info)
            else:
                x = extract(net, den, cached(src, tag, normal), ids, S["repeats"], seed_for(tag), pace)
                x.update(ids=ids)
                store_pack(path, x, info)
            tgt_ok = a["pred"][ids] == b["label"]
            wrong = x["pred"] != b["label"]
            joint = tgt_ok & wrong & b["success"]
            for method in EX["methods"]:
                hit = score(x, method) > thresholds(a, method)[a["fold"][ids]]
                rows.append(dict(source=src, model=target, tag=tag, method=method, n=len(hit),
                                 target_clean_ok=tgt_ok.sum(), both_eligible=(tgt_ok & b["success"]).sum(),
                                 target_wrong=(tgt_ok & wrong).sum(), joint=joint.sum(),
                                 joint_hits=hit[joint].sum(), tpr_joint=mean(hit[joint]),
                                 tpr_target=mean(hit[tgt_ok & wrong]), tpr_all=mean(hit),
                                 tpr_still_correct=mean(hit[tgt_ok & ~wrong])))
            table("transfer", rows)
            print("transfer", src, target, tag, int(joint.sum()), round(time.monotonic()-start, 1), flush=True)
        del net


def stability(names):
    rows = []
    for name in names:
        normal = scores_for(name, "normal")
        for role in ["normal", "external", *TAGS]:
            x = scores_for(name, role)
            mask = x["success"] if role in TAGS else np.ones(len(x["ids"]), bool)
            for key in EX["methods"]:
                for k in EX["repeat"]["counts"]:
                    draw = slice(0, k)
                    cut = thresholds(normal, key, draw)
                    hit = score(x, key, draw) > cut[x["fold"]]
                    rows.append(dict(model=name, tag=role, method=key, draws=k,
                                     n=mask.sum(), alarms=hit[mask].sum(), rate=mean(hit[mask])))
    table("repeats", rows)


def independent(normal, den, pace):
    cfg = EX["repeat"]
    rows = []
    for name in cfg["models"]:
        net = classifier(name)
        base = scores_for(name, "normal")
        rng = np.random.default_rng(cfg["sample_seed"])
        for tag in cfg["roles"]:
            path = DIR / "independent" / name / (tag + ".npz")
            info = meta("independent", name, tag)
            a = scores_for(name, tag)
            valid = a["success"] if tag in TAGS else np.ones(len(a["ids"]), bool)
            sel = sample(rng, valid, cfg["per_role"])
            if current(path, info):
                b = read_pack(path, info)
            else:
                x, _ = inputs(name, tag, normal)
                ids = a["ids"][sel]
                b = extract(net, den, x[sel], ids, S["repeats"], cfg["seed"], pace)
                b.update(ids=ids, sel=sel)
                store_pack(path, b, info)
                del x
            require(np.array_equal(b["sel"], sel), "stability sample")
            for key in EX["methods"]:
                line = thresholds(base, key)[a["fold"][sel]]
                first = score(a, key)[sel] > line
                second = score(b, key) > line
                rows.append(dict(model=name, tag=tag, method=key, n=len(sel),
                                 first=first.sum(), second=second.sum(),
                                 switches=(first != second).sum(), change=mean(first != second),
                                 both=(first & second).sum(), either=(first | second).sum(),
                                 rebatched_pred_changes=(a["pred"][sel] != b["pred"]).sum()))
            table("independent", rows)
            print("repeat", name, tag, len(sel), flush=True)
        del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["mechanism", "stability", "transfer", "independent"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if "stability" in args.parts:
        stability(MODELS)
    if any(k != "stability" for k in args.parts):
        den = load_denoiser(read(OUT / "selection.json")["chosen"])
        normal, pace = clean("normal"), Pace()
        for k in args.parts:
            if k != "stability":
                {"mechanism": mechanisms, "transfer": transfer, "independent": independent}[k](normal, den, pace)
