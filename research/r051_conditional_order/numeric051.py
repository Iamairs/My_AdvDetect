"""Compare independent CPU 64-bit forward passes with the single-swap GPU responses."""
import argparse
import numpy as np
import torch

from common051 import Q, data, setup, require, select_images, save_table
from capture051 import load
from order051 import trained, predict
from scores051 import read_scores, score_batch
from ablate051 import C, K
from approx051 import cpu_net

N = C["numerics"]


@torch.inference_mode()
def oracle(model, x, record, i, j):
    coords = record["coords"][j]
    y = np.repeat(x[i:i+1], len(j)+1, axis=0).astype(np.float64)
    # Independent: loop over copies, exchange scalars in numpy, verify the two changed addresses.
    for t, (a, b) in enumerate(coords, 1):
        v = y[t].reshape(-1)
        v[a], v[b] = v[b], v[a]
        require(np.count_nonzero(y[t] != y[0]) in (0, 2), "wrong operation")
    z = model(torch.from_numpy(y)).numpy()
    d = z[:1] - z[1:]
    v = np.abs(z[0] - record["z"][i]).max()
    e = record["delta"][i, j].astype(float)
    a, b = np.triu_indices(z.shape[1], 1)
    cpu, gpu = d[:, a]-d[:, b], e[:, a]-e[:, b]
    use = abs(gpu) > Q["min_logit_diff"]
    return dict(base_error=v, response_error=abs(e-d).max(), margin_error=abs(cpu-gpu).max(),
                comparisons=use.sum(), discordant=(np.sign(cpu[use]) != np.sign(gpu[use])).sum(),
                near_threshold=((abs(cpu) > Q["min_logit_diff"]) != use).sum())


def verify(tag, net, confidence, clean):
    rng = np.random.default_rng(N["seed"])
    x, idx = select_images(tag, clean)
    p = load(tag, K)
    require(np.array_equal(idx, p["index"]), tag)
    sample = rng.choice(len(x), N["samples"], replace=False)
    rows = []
    for i in sample:
        j = rng.choice(K, N["queries"], replace=False)
        row = oracle(net, x, p, i, j)
        rows.append(dict(tag=tag, sample=i, **row))
    target = read_scores(tag, K)["corrected_max"]
    logits, diff = predict(confidence, x, p["coords"])
    sensitivity = []
    for scale in N["feature_scales"]:
        val = score_batch(p["z"], p["delta"], logits, diff, scale * Q["min_logit_diff"],
                          np.random.default_rng(Q["shuffle_seed"]).permutation(K))["corrected_max"]
        if scale == 1:
            np.testing.assert_allclose(val, target, atol=1e-6, rtol=1e-6)
        sensitivity.append(dict(tag=tag, count=len(x), scale=scale,
                                max_change=abs(val-target).max(), median_change=np.median(abs(val-target)),
                                correlation=np.corrcoef(val, target)[0, 1]))
    return rows, sensitivity


def main(tags, prefix):
    setup()
    torch.set_num_threads(N["threads"])
    net = cpu_net().double().to(memory_format=torch.contiguous_format)
    clean = data.clean("normal")
    model = trained()
    numerical, sensitivity = [], []
    for tag in tags:
        a, b = verify(tag, net, model, clean)
        numerical.extend(a)
        sensitivity.extend(b)
        print(tag, max(v["response_error"] for v in a), "discordant", sum(v["discordant"] for v in a),
              "correlation", min(v["correlation"] for v in b), flush=True)
    frame = save_table(prefix+"numerics", numerical)
    save_table(prefix+"tolerance", sensitivity)
    require(frame.response_error.max() <= N["tolerance"], "CPU replay disagreement")
    require(frame.discordant.sum() == 0, "idempotent signs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    main(args.tags or Q["priority"], "sample_" if args.tags else "")
