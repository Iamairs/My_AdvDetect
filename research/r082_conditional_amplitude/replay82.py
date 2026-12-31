"""Replay numerical differences only. Never change fitted model, scores or calibration."""
import copy

from model82 import (ROOT, OUT, HERE, P, np, yaml, digest, read, write, check,
                     archive, reader, score, indices, S, blocks)
from pixel82 import (torch, frozen, setup, Cooler, prepare, predict, DEST)
from report82 import collect, panels, save, auc

R = yaml.safe_load((HERE/"replay.yaml").read_text(encoding="utf-8"))
G, CPU = R["gpu_replay"], R["consistent"]


@torch.inference_mode()
def capture(net, batch, device):
    bank = []
    handle = net.backbone.layer4[-1].relu.register_forward_pre_hook(
        lambda m, a:bank.append(a[0].mean((2,3)).clone()))
    try:
        z = net(torch.as_tensor(batch, device=device))
    finally:
        handle.remove()
    check(len(bank)==2, "feature location")
    return bank[-1].cpu().numpy(), z.cpu().numpy()


def raw_images(d, normal, tag, ids):
    if tag=="normal":
        return normal, ids
    if tag=="external":
        a = d.subset(P["model"], tag)
        raw = d.external()
    else:
        src, _, part = tag.rpartition("__")
        name = src or P["model"]
        a = d.subset(name, part)
        raw = d.cached(name, part, normal)
    loc = {v:i for i,v in enumerate(a["ids"])}
    return raw, np.array([loc[v] for v in ids])


def sample_gpu(net, raw, selection, cool):
    slots = np.unique(np.array([0,len(selection)-1]))
    feats, classes = [], []
    for slot in slots:
        i = selection[slot]
        start = i // G["batch"] * G["batch"]
        cool()
        with torch.backends.cudnn.flags(enabled=True, benchmark=G["benchmark"],
                                       deterministic=G["deterministic"],allow_tf32=G["cudnn_tf32"]):
            h, z = capture(net, raw[start:start+G["batch"]],G["device"])
        feats.append(h[i-start])
        classes.append(int(z[i-start].argmax()))
    return slots, np.asarray(feats), np.asarray(classes)


def main():
    setup()
    names, cuts, packs = collect()
    net, par, rms, _ = frozen()
    d = reader()
    from base057 import checked_model
    gpu = checked_model()
    cpu = copy.deepcopy(gpu).to(CPU["device"])
    torch.set_num_threads(CPU["threads"])
    raw, cool = d.clean("normal"), Cooler()
    verified, rerun = {}, {}
    for key, pk in packs.items():
        full, sel = raw_images(d, raw, key, pk["ids"])
        xx = np.ascontiguousarray(full[sel])
        b = blocks(xx)
        with np.load(OUT/"scores"/(key+".npz")) as ref:
            expect = ref["signed"]
            np.testing.assert_allclose(ref["blocks"], b, atol=2.e-7)
        if "__" not in key:
            sampled, hv, pv = sample_gpu(gpu, full, sel, cool)
            np.testing.assert_array_equal(pv,pk["pred"][sampled])
            replay_error = float(abs(hv-expect[sampled]).max())
            check(replay_error < R["verify_max_error"],(key,replay_error))
        else:
            replay_error = None
        pairs = [capture(cpu,xx[i:i+CPU["batch"]],CPU["device"])
                 for i in range(0,len(xx),CPU["batch"])]
        h, logits = [np.concatenate(v) for v in zip(*pairs)]
        new = logits.argmax(1)
        cpu_error = float(abs(h-expect).max())
        if "__" in key:
            check(cpu_error < R["verify_max_error"],key)
        linear = score(b,dict(signed=h,pred=new),par)
        learned = predict(net,prepare(b,h,par,rms)[0],cool)
        vals = np.c_[linear,learned]
        rerun[key] = dict(pred=new,values=vals)
        verified[key] = dict(cpu_max_abs=cpu_error,original_sample_max=replay_error,
                            changed_label=int(sum(new!=pk["pred"])),
                            recovered=int(sum((new==pk["label"]) & (pk["label"]!=pk["pred"]))),
                            mean_abs_delta=np.mean(abs(vals-pk["values"]),0).tolist())
        print(key,len(sel),"GPU",replay_error,"CPU",cpu_error,"pred changes",verified[key]["changed_label"],flush=True)
    nf, baseline = rerun["normal"],packs["normal"]
    pos = {v:i for i,v in enumerate(baseline["ids"])}
    results = []
    for src, tag, key in panels():
        orig = packs[key]
        ii = [pos[i] for i in orig["ids"]]
        valid = (nf["pred"][ii]==orig["label"]) & (rerun[key]["pred"]!=orig["label"])
        for label, mask in [("same_rows",np.ones_like(valid)),("still_success",valid)]:
            for j,name in enumerate(names):
                x=nf["values"][:,j]
                y=rerun[key]["values"][mask,j]
                threshold=indices(x,S["alpha"])
                results.append(dict(source=src,attack=tag,method=name,rows=label,n=len(y),
                                    auroc=auc(x,y),tpr5=np.mean(y>threshold),
                                    fixed_fpr=np.mean(x>cuts[j]),fixed_tpr=np.mean(y>cuts[j])))
    save("replay.csv",results)
    write(OUT/"replay.json",dict(code=digest(HERE/"replay82.py"), protocol=digest(HERE/"replay.yaml"),
          report=digest(OUT/"report.json"), table=digest(OUT/"replay.csv"), groups=verified))


if __name__=="__main__":
    main()
