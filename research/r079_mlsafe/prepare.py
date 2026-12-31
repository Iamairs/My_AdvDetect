"""Prepare the paper reference training split. No evaluation data is used here."""
from itertools import product

import numpy as np
import torch

from common79 import HERE, P, OUT, binding, d, networks, pace
from advdetect.attacks.standard.library import build_attack
from texture79 import describe, fit_bounds, NAMES

CFG = P["paper"]


def supervised_pairs(net, x, y):
    conditions = list(product(CFG["train_attacks"], CFG["budgets"]))
    seed = CFG["seed"]
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(x))
    groups = np.array_split(order, len(conditions))
    result, source = np.empty_like(x), np.empty(len(x), dtype=np.int64)
    tags = []
    for i, ((method, budget), ids) in enumerate(zip(conditions, groups, strict=True)):
        spec = dict(name=method, epsilon=budget/255, steps=CFG["pgd_steps"],
                    step_size=CFG["pgd_step"]/255, random_start=True)
        attack = build_attack(net, spec)
        for start in range(0, len(ids), P["feature_batch"]):
            pace()
            idx = ids[start:start + P["feature_batch"]]
            image = torch.from_numpy(x[idx]).cuda()
            label = torch.from_numpy(y[idx]).long().cuda()
            attacked = attack(image, label).detach()
            assert (attacked - image).abs().max() <= budget / 255 + 1e-6
            result[idx] = attacked.cpu().numpy()
        source[ids] = i
        tags.append(f"{method}_{budget}_255")
        print("independent supervised fit", tags[-1], len(ids), flush=True)
    assert np.isfinite(result).all() and 0 <= result.min() and result.max() <= 1
    return result, source, tags


def training_binding():
    return dict(**binding(), texture=P["texture"], layers=P["layers"], raw=P["conv_layers"],
                sources={f: d.digest(HERE/f) for f in ("prepare.py", "maps79.py", "texture79.py")})


def main():
    models = networks()
    x, y = d.clean("fit"), d.labels("fit")
    bounds = fit_bounds(models, x)
    print("limits", {k: v.tolist() for k, v in bounds.items()}, flush=True)
    pred, clean = describe(models, x, bounds)
    vals = {k: v.numpy() for k, v in clean.items()}
    vals.update({"bounds_" + k: v.cpu().numpy() for k, v in bounds.items()})
    vals.update(pred=pred, label=y)
    d.store_pack(OUT / "fit_clean.npz", vals, dict(**training_binding(), feature_names=NAMES))
    print("normal fitting data", len(x), int((pred == y).sum()), flush=True)
    images, condition, tags = supervised_pairs(models[0], x, y)
    adv_pred, adv = describe(models, images, bounds)
    payload = {k: v.numpy() for k, v in adv.items()}
    payload.update(pred=adv_pred, condition=condition, label=y)
    d.store_pack(OUT / "fit_supervised.npz", payload, dict(
        **training_binding(), config=CFG, clean=d.digest(OUT / "fit_clean.npz"), attacks=tags))
    print("training successes", [int(((pred == y) & (adv_pred != y) & (condition == i)).sum())
                                 for i in range(len(tags))])


if __name__ == "__main__":
    main()
