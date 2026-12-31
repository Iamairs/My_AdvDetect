"""Fit a single normal-only prototype and choose the epoch by normal validation loss."""
import shutil
import time

from model82 import (archive, write, reader, check, pack_pixels, digest, OUT, HERE, np,
                     S, calibrate, locked)
from pixel82 import (C, DEV, Pixel, Cooler, setup, prepare, predict, frozen, signature,
                     DEST, torch, F)


def group(tag, par, d, inv, rms=None):
    check(tag in ("fit", "dev", "cal17"), "normal data only")
    a = archive.load(tag, inv)
    np.testing.assert_array_equal(a["label"], d.labels(tag))
    b = pack_pixels(tag, d.clean(tag), a, inv)
    check((tag == "fit") == (rms is None) and len(b) == S[tag], tag)
    return prepare(b, a["signed"], par, rms)


def main():
    setup()
    if (DEST / "lock.json").exists():
        print("Already fitted", frozen()[-1])
        return
    DEST.mkdir(exist_ok=True)
    par, inv, d = locked(), archive.inventory(), reader()
    train, rms = group("fit", par, d, inv)
    dev, _ = group("dev", par, d, inv, rms)
    symbols, features, _ = [x.to(DEV) for x in train]
    net, cool = Pixel().to(DEV), Cooler()
    print("Parameters", sum(p.numel() for p in net.parameters()), "rms", rms, "device", DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=C["learning_rate"], weight_decay=C["decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C["epochs"], eta_min=C["min_lr"])
    history = []
    best = float("inf")
    start = time.perf_counter()
    check(C["selection"] == "mean_joint_nll", "selection")
    for epoch in range(1, C["epochs"]+1):
        net.train()
        loss_sum = 0.
        for ids in torch.randperm(len(symbols), device=DEV).split(C["batch"]):
            cool()
            opt.zero_grad(set_to_none=True)
            y = symbols[ids]
            logits = net.both(y, features[ids])
            loss = F.cross_entropy(logits, torch.cat([y, y]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), C["gradient_clip"], error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item() * len(ids)
        scores = predict(net, dev, cool)
        quality = float(scores[:, 1:3].mean())
        detail = dict(epoch=epoch, train=loss_sum/len(symbols), dev=quality,
                      dev_given=scores[:, 1].mean(), dev_hidden=scores[:, 2].mean(),
                      lr=opt.param_groups[0]["lr"], seconds=time.perf_counter()-start,
                      sampled_temp=cool.peak, cooling=cool.paused)
        history.append(detail)
        if quality < best:
            best, selected = quality, epoch
            torch.save(net.state_dict(), DEST/"best.pt")
        sched.step()
        write(DEST / "history.json", history)
        print(f"Epoch {epoch:02} train {detail['train']:.5f} dev {quality:.5f} "
              f"given {detail['dev_given']:.5f} hidden {detail['dev_hidden']:.5f} "
              f"peak {cool.peak}C t={detail['seconds']:.1f}s", flush=True)
    net.load_state_dict(torch.load(DEST/"best.pt", map_location=DEV, weights_only=True))
    dev_values = predict(net, dev, cool)
    np.testing.assert_allclose(dev_values[:, 1:3].mean(), best, atol=1e-7)
    cal, _ = group("cal17", par, d, inv, rms)
    cv = predict(net, cal, cool)
    np.savez_compressed(DEST/"source.npz", dev=dev_values, cal17=cv)
    shutil.copyfile(HERE/"pixel.yaml", DEST/"pixel.yaml")
    files = {k:digest(DEST/k) for k in ("best.pt", "history.json", "source.npz", "pixel.yaml")}
    write(DEST/"lock.json", dict(linear=digest(OUT/"lock.json"), code=signature(), files=files,
          parameters=sum(p.numel() for p in net.parameters()), torch=str(torch.__version__),
          device=torch.cuda.get_device_name() if DEV=="cuda" else DEV, rms=rms, epoch=selected,
          cut=calibrate(cv).tolist(), scores=C["scores"], peak=cool.peak, cooling=cool.paused))
    print("Selected", selected, "cuts", frozen()[-1], flush=True)


if __name__ == "__main__":
    main()
