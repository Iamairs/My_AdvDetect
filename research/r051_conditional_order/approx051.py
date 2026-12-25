"""Post-hoc cost check on the identical frozen network, never used for the exact score."""
import argparse
import time

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr

from common051 import HERE, MODEL, P, Q, ROOT, data, select_images, setup, require, save_table
from capture051 import load
from scores051 import read_scores, score_batch
from order051 import trained, predict
from advdetect.models.mstar import MstarClassifier

A = yaml.safe_load((HERE / "approx.yaml").read_text("utf-8"))


def cpu_net():
    cfg, binding = data.inventory(MODEL)
    require(P["weight"] == binding["checkpoint_sha256"], "weight")
    ck = data.checked(ROOT / cfg["checkpoint"], P["weight"])
    net = MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).to(memory_format=torch.channels_last)


def estimate(net, images, coords):
    # Read the local directional derivative of each logit for this one exchange.
    a, b = torch.as_tensor(coords).unbind(dim=1)
    blocks = []
    for batch in torch.from_numpy(images).split(A["batch"]):
        x = batch.contiguous(memory_format=torch.channels_last).detach().requires_grad_(True)
        z = net(x)
        h = x.detach().flatten(1)
        diff = h[:, a] - h[:, b]
        columns = []
        for i in range(z.shape[1]):
            g = torch.autograd.grad(z[:, i].sum(), x, retain_graph=i+1 < z.shape[1])[0].flatten(1)
            columns.append((g[:, a] - g[:, b]) * diff)
        blocks.append(torch.stack(columns, dim=2))
    return torch.cat(blocks).numpy()


def check(tag, net, model, clean):
    k = max(Q["counts"])
    x, _ = select_images(tag, clean)
    sub = np.random.default_rng(A["seed"]).permutation(len(x))[:A["n"]]
    record = load(tag, k)
    a = read_scores(tag, k)
    coord = record["coords"]
    z, exact = record["z"][sub], record["delta"][sub]
    logits, diff = predict(model, x[sub], coord)
    start = time.perf_counter()
    linear = estimate(net, x[sub], coord)
    seconds = time.perf_counter()-start
    tol = Q["min_logit_diff"]
    perm = np.random.default_rng(Q["shuffle_seed"]).permutation(k)
    approx = score_batch(z, linear, logits, diff, tol, perm)
    i, j = np.triu_indices(z.shape[1], 1)
    v = exact[:, :, i] - exact[:, :, j]
    w = linear[:, :, i] - linear[:, :, j]
    use = abs(v) > tol
    good = (abs(w) > tol) & (np.sign(v) == np.sign(w))
    small = (abs(diff) * 255 <= A["small_gap_255"])[:, :, None]
    result = dict(tag=tag, n=len(sub), time_cpu=seconds, observations=use.sum(),
                  agreement=good[use].mean(), agreement_small=good[use & small].mean(),
                  agreement_large=good[use & ~small].mean())
    for key in ("corrected_max", "raw_max", "corrected_winner", "corrected_top2"):
        target, approx_value = a[key][sub], approx[key]
        result[key+"_rank"] = float(spearmanr(target, approx_value).statistic)
        result[key+"_mae"] = abs(target-approx_value).mean()
        result[key+"_avg"] = target.mean()
        result[key+"_approx_avg"] = approx_value.mean()
    result["pass"] = (result["agreement"] >= A["min_agreement"] and
                      result["corrected_max_rank"] >= A["min_rank_correlation"])
    print(tag, "agreement,rank,mae", *[round(result[t], 4) for t in
          ("agreement", "corrected_max_rank", "corrected_max_mae")], "passed", result["pass"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    setup()
    torch.set_num_threads(A["cpu_threads"])
    net, model, clean = cpu_net(), trained(), data.clean("normal")
    results = [check(t, net, model, clean) for t in args.tags or A["roles"]]
    save_table("approx_first" if not args.tags or args.tags == A["roles"] else "approx", results)
