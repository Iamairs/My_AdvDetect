"""Normal-only training. Both networks start from the same random dictionary."""
import copy
import time

from sparse92 import (P, T, OUT, Recurrent, flow, prepare, centered, signature, digest,
                      check, np, torch, write, save)


def train(x, validation, tag):
    torch.manual_seed(T["seed"])
    steps = T["loss_steps"] if tag == "multi" else [1]
    net = Recurrent().to(T["device"])
    opt = torch.optim.Adam(net.parameters(), lr=T["lr"])
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["epochs"], T["final_lr"])
    history, best = [], np.inf
    start = time.perf_counter()
    for epoch in range(1, T["epochs"]+1):
        net.train()
        total = 0.
        for ids in torch.randperm(len(x)).split(T["batch"]):
            batch = x[ids]
            opt.zero_grad(set_to_none=True)
            loss = net(batch, steps)
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(ids)
        lr.step()
        with torch.no_grad():
            net.eval()
            metric = net(validation, steps).item()
            history.append(dict(model=tag, epoch=epoch, loss=total / len(x), dev=metric))
            if metric < best:
                best, record, state = metric, history[-1], copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 10 == 0 or epoch == T["epochs"]:
            print(tag, epoch, round(total/len(x), 3), round(metric, 3), "seconds", round(time.perf_counter()-start, 2))
    torch.save({k: v.cpu() for k, v in state.items()}, OUT / (tag+".pt"))
    return history, record


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    check(not (OUT/"fit.json").exists(), "training already recorded")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, head, scenes = flow.normal_sets()
    par = prepare(rows["fit"], head)
    np.savez_compressed(OUT/"params.npz", **par)
    x = []
    for tag in ("fit", "dev"):
        r = rows[tag]
        q = centered(r[P["features"]], r["deep"].astype(float), par,
                     fit=r["label"] if tag == "fit" else None)
        x.append(torch.as_tensor(q/par["rms"], dtype=torch.float32, device=T["device"]))
    history, selected = [], {}
    for tag in ("multi", "one"):
        log, selected[tag] = train(*x, tag)
        history.extend(log)
    save(OUT/"training.csv", history)
    files = {k: digest(OUT/k) for k in ("training.csv", "multi.pt", "one.pt", "params.npz")}
    write(OUT/"fit.json", dict(code=signature(), chosen=selected, scenes=scenes, files=files,
          torch=str(torch.__version__), numpy=np.__version__, device=T["device"]))
    print("selected by normal dev", selected)


if __name__ == "__main__":
    main()
