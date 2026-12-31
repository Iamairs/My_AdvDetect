"""Learn ordered codes on clean, frozen features. Compare with the same net without nesting."""
import copy
import shutil
import sys
import time

from common87 import (OUT, HERE, W, DIMS, T, C, P, Codec, base, check, digest, np, torch, write,
                      save, signature, trained, coordinates)


def parameters(rows, head, scenes):
    x = rows["deep"].astype(float)
    w, b = head["weight"].astype(float), head["bias"].astype(float)
    par = dict(center=x.mean(0), scale=np.sqrt(np.mean((x-x.mean(0))**2)), weight=w, bias=b,
               source_scenes=np.asarray(scenes),
               order=np.random.default_rng(C["shuffle_seed"]).permutation(DIMS[-1]))
    a = coordinates(x, par)
    _, v = np.linalg.eigh(a.T @ a)
    par["pca"] = v[:, ::-1][:, :DIMS[-1]].copy()
    # Subtract the common logit shift. Centering over the training set removes the fixed intercept.
    head_map = par["scale"] * (w - w.mean(0)).T
    par["projection"] = head_map / np.sqrt(np.mean((a @ head_map)**2))
    check(np.linalg.matrix_rank(head_map) == w.shape[0] - 1, "head rank")
    for key in ("deep", "signed"):
        md = base.archive.md_fit(rows[key], rows["label"])
        par.update({key+"_"+k: g for k, g in zip(("mu", "sd", "means", "inv"), md)})
    return par


def loss(net, x, proj, variant):
    y = net(x, full=variant == "full")
    diff = y - x[:, None]
    per_prefix = diff.square().mean((0, 2))
    if variant == "distill":
        per_prefix = per_prefix + (diff @ proj).square().mean((0, 2))
    return per_prefix.mean()


def train(variant, fit, dev, proj):
    torch.manual_seed(T["seed"])
    net = Codec().to(T["device"])
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["min_lr"])
    history, best = [], float("inf")
    for epoch in range(1, T["epochs"]+1):
        total = 0.
        for idx in torch.randperm(len(fit)).split(T["batch"]):
            opt.zero_grad(set_to_none=True)
            cost = loss(net, fit[idx], proj, variant)
            cost.backward()
            opt.step()
            total += float(cost.detach()) * len(idx)
        with torch.no_grad():
            val = float(loss(net, dev, proj, variant))
        check(np.isfinite(val), "dev loss")
        history.append(dict(variant=variant, epoch=epoch, fit=total/len(fit), dev=val,
                            lr=opt.param_groups[0]["lr"]))
        if val < best:
            best, chosen, state = val, dict(epoch=epoch, loss=val), copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 20 == 0:
            print(variant, epoch, "fit", round(total/len(fit), 6), "dev", round(val, 6), flush=True)
        sched.step()
    torch.save(state, OUT / (variant + ".pt"))
    return history, chosen


def main():
    if (OUT / "fit.json").exists():
        print("verified", trained()[2]["chosen"])
        return
    OUT.mkdir(exist_ok=True, parents=True)
    torch.use_deterministic_algorithms(True)
    data, head, scenes = base.prev.normal_sets()
    par = parameters(data["fit"], head, scenes)
    np.savez_compressed(OUT / "params.npz", **par)
    arrays = [coordinates(data[k]["deep"], par) for k in ("fit", "dev")] + [par["projection"]]
    tensors = [torch.as_tensor(x, dtype=torch.float32, device=T["device"]) for x in arrays]
    history, chosen = [], {}
    for variant in T["variants"]:
        start = time.perf_counter()
        rows, chosen[variant] = train(variant, *tensors)
        history.extend(rows)
        chosen[variant]["seconds"] = time.perf_counter() - start
    save("training.csv", history)
    shutil.copyfile(HERE / "protocol.yaml", OUT / "protocol.yaml")
    files = ["training.csv", "params.npz", "protocol.yaml", *(k+".pt" for k in T["variants"])]
    groups = {k: dict(n=len(d["scene"]), scenes=len(set(d["scene"]))) for k, d in data.items()}
    ref = base.archive.P
    write(OUT / "fit.json", dict(code=signature(), files={k: digest(OUT / k) for k in files},
          chosen=chosen, data=ref["manifest_sha"], weight=ref["weight_sha"], inventory=ref["inventory_sha"],
          base=P["base"], groups=groups, seed=T["seed"], parameters=sum(p.numel() for p in Codec().parameters()),
          python=sys.version, torch=str(torch.__version__), numpy=np.__version__))
    print("fit", trained()[2]["chosen"])


if __name__ == "__main__":
    main()
