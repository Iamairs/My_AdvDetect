"""Matched single-layer controls for supervised ML-SAFE. layer3 is already in paper.py."""
import torch

from common79 import OUT, P, d, evaluate, networks
from maps79 import map_batches
from paper import fit, CFG
from research.r079_mlsafe.prepare import training_binding
from texture79 import features


def main():
    dest = OUT / "layers"
    dest.mkdir(exist_ok=True, parents=True)
    normal = d.read_pack(OUT / "fit_clean.npz", training_binding())
    positive = d.read_pack(OUT / "fit_supervised.npz", dict(
        **training_binding(), config=CFG, clean=d.digest(OUT / "fit_clean.npz")))
    clean = torch.from_numpy(normal["guided"])
    adv = torch.from_numpy(positive["guided"])
    bounds = torch.from_numpy(normal["bounds_guided"]).cuda()
    heads, training = {}, {}
    for i, layer in enumerate(P["layers"]):
        if layer == "layer3":
            continue
        for seed in P["seeds"]:
            print("single layer", layer, seed, flush=True)
            key = f"{layer}_{seed}"
            head, training[key] = fit(clean[:, i:i+1], adv[:, i:i+1], seed)
            heads[key] = (i, head)
    state = {k: (i, net.state_dict()) for k, (i, net) in heads.items()}
    torch.save(state, dest / "heads.part")
    (dest / "heads.part").replace(dest / "heads.pt")
    models = networks()

    def score(images):
        preds, rows = [], []
        for pred, maps, _ in map_batches(models, images):
            preds.append(pred.cpu())
            rows.append(features(maps["guided"], bounds).cpu())
        x = torch.cat(rows)
        return torch.cat(preds).numpy(), {k: head(x[:, i:i+1]).numpy() for k, (i, head) in heads.items()}

    _, cal = score(d.clean("cal17"))
    meta = dict(training_accuracy=training, heads=d.digest(dest / "heads.pt"),
                normal=d.digest(OUT / "fit_clean.npz"), supervised=d.digest(OUT / "fit_supervised.npz"))
    evaluate("layers", cal, score, meta)


if __name__ == "__main__":
    main()
