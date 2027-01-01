"""Train on fit and select with dev. No calibration or evaluation data in this stage."""
import copy
import time
from phase97 import (T, OUT, B, DEV, torch, np, tensor, write, check, digest, save, normal,
                     inputs, archive, old, power_map, Speed, prepare, features, signature,
                     spectrum, paced, transform)


def train():
    check(not (OUT/"training.json").exists(), "trained")
    OUT.mkdir(parents=True, exist_ok=True)
    code = signature()
    torch.manual_seed(T["seed"])
    d = old.reader()
    pace, inv, circuit = d.Pace(), archive.inventory(), inputs.Circuit()
    x, m = normal(d, "fit", inv)
    dev, val = normal(d, "dev", inv)
    check(not set(m["scene"]) & set(val["scene"]), "overlap")
    par = prepare()
    sd, invcov = tensor(par["deep_sd"]), tensor(par["deep_inv"])
    power = power_map(x)
    field = Speed(power)
    par["fixed"] = field().detach().cpu().numpy()
    par["power_fit"] = power.cpu().numpy()
    opt = torch.optim.Adam(field.parameters(), lr=T["lr"])
    with torch.no_grad():
        for group, meta in ((x,m), (dev,val)):
            chunks = []
            for chunk in np.array_split(group, int(np.ceil(len(group)/T["batch"]))):
                with paced(pace):
                    chunks.append(features(circuit, tensor(chunk))[0].cpu())
            h = torch.cat(chunks)
            np.testing.assert_array_equal(circuit.net.fc(h.to(DEV)).argmax(1).cpu().numpy(), meta["pred"])
            diff = np.abs(h.numpy()-meta["deep"]).max()
            print("same-device targets, max change from original cache", float(diff))
            check(diff < 0.005, "cache mismatch")
            meta["deep"] = h.numpy()
    start, history, best = time.monotonic(), [], np.inf

    def loss(xb, target, time):
        view = transform(spectrum(tensor(xb)), time*field()).clamp(0, 1)
        h, _ = features(circuit, view)
        drift = (h-tensor(target))/sd
        return ((drift@invcov)*drift).sum(1).mean()

    for epoch in range(T["epochs"]+1):
        field.train()
        total = 0.
        if epoch:
            for ids in torch.randperm(len(x)).split(T["batch"]):
                with paced(pace):
                    opt.zero_grad(set_to_none=True)
                    direction = (torch.randint(2, (len(ids),1,1,1), device=DEV)*2-1).float()
                    err = loss(x[ids.numpy()], m["deep"][ids.numpy()], direction)
                    err.backward()
                    opt.step()
                    total += err.item()*len(ids)
        field.eval()
        with torch.no_grad():
            value = 0.
            for ids in np.array_split(np.arange(len(dev)), int(np.ceil(len(dev)/T["batch"]))):
                with paced(pace):
                    value += sum(loss(dev[ids], val["deep"][ids], s).item() for s in (-1,1))*len(ids)/2
            value /= len(dev)
            rate = field()
            rms = torch.sqrt((2*(1-rate.cos())*power).sum()).item()*255.
            check(abs(rms-B["target255"]) < 1.e-4 and np.isfinite(value), "movement")
        if value < best:
            best, chosen, state = value, epoch, copy.deepcopy(field.state_dict())
        print(epoch, "dev", round(value, 4), "rms", round(rms, 5), "seconds", round(time.monotonic()-start,1))
        history.append(dict(epoch=epoch, fit=total/len(x) if epoch else "", dev=value, rms=rms))
    field.load_state_dict(state)
    with torch.no_grad():
        rate = field()
        par["omega"] = rate.cpu().numpy()
        y = tensor(dev[:8])
        z = spectrum(y)
        end = transform(z, rate)
        recon = transform(spectrum(end), -rate)
        error = (y-recon).abs().max().item()
        spectral_error = (spectrum(end).abs()-z.abs()).abs().max().item()
        check(max(error, spectral_error)<1.e-5, "inverse")
    save(OUT/"training.csv", history)
    np.savez_compressed(OUT/"params.npz", **par)
    torch.save({k: v.cpu() for k, v in state.items()}, OUT/"field.pt")
    check(code == signature(), "code changed")
    files = {k: digest(OUT/k) for k in ("params.npz","field.pt","training.csv")}
    write(OUT/"training.json", dict(code=code, files=files, epoch=chosen, inverse=error,
          magnitude_error=spectral_error, parameters=sum(p.numel() for p in field.parameters()),
          weight=archive.P["weight_sha"], torch=str(torch.__version__), device=torch.cuda.get_device_name()))
    print("chosen", chosen, "inverse and spectral error", error, spectral_error)


if __name__ == "__main__":
    train()
