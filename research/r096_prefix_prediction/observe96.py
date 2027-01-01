"""Normal-only prefix experiment. No input transforms at inference or test-set access."""
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"r093_activation_integration"))
import integrate93 as inputs
from integrate93 import (np, torch, old, archive, prior, read, write, check, digest, normal,
                         save, paced, validate, hash_array, Circuit, DEVICE)

P = yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
I, T = P["input"], P["train"]
OUT = ROOT/P["output"]
N = len(I["channels"])
check(P["reference"] == inputs.P["reference"] and P["check"]["target_position"] == N, "scope")


def signature():
    files = [HERE/f for f in ("protocol.yaml", "observe96.py")]
    files += [ROOT/I["ordinary"], inputs.HERE/"integrate93.py", prior.HERE/"inputs91.py"]
    return {str(k.relative_to(ROOT)): digest(k) for k in files}


@torch.inference_mode()
def collect(net, x, pace):
    validate(x)
    # Use only fixed-depth channel means. The pre-activation target never enters the context.
    views, target = [], []
    def hidden(module, args, out):
        views.append(out.mean((2, 3)))
    def end(module, args):
        target.append(args[0].mean((2, 3)))
    handles = [m.register_forward_hook(hidden) for m in [net.net.maxpool, *net.blocks[:-1]]]
    handles.append(net.blocks[-1].relu.register_forward_pre_hook(end))
    batches = []
    try:
        for t in torch.from_numpy(x).split(I["batch"]):
            views.clear()
            target.clear()
            with paced(pace):
                pred = net.classifier(t.to(DEVICE)).argmax(1)
                check(len(views) == N and len(target) == 2, "observations")
                check([v.shape[1] for v in views] == I["channels"], "input channels")
                row = dict(observed=torch.cat(views, 1), y=target[-1], pred=pred)
                batches.append({k: v.cpu().numpy() for k, v in row.items()})
    finally:
        for h in handles:
            h.remove()
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def ordinary(x):
    params = yaml.safe_load((ROOT/I["ordinary"]).read_text(encoding="utf-8"))["noise"]["additional"]
    yield "brightness", (x*params["brightness"]["gain"]).clip(0, 1)
    p = params["speckle"]
    noise = np.random.default_rng(p["seed"]).standard_normal(x.shape, dtype=np.float32)
    yield "speckle", (x + noise * (p["sigma"] * x)).clip(0, 1)


def capture():
    check(not (OUT/"observations.json").exists(), "observations exist")
    OUT.mkdir(parents=True, exist_ok=True)
    net, d, inv = Circuit(), old.reader(), archive.inventory()
    pace, scenes, sets = d.Pace(), set(), {}

    def store(tag, x, row, original=True):
        values = collect(net, x, pace)
        if original:
            np.testing.assert_array_equal(values["pred"], row["pred"])
            np.testing.assert_allclose(values["y"], row["signed"], atol=1.e-3, rtol=1.e-3)
        file = OUT/(tag+".npz")
        np.savez_compressed(file, **values, label=row["label"], scene=row["scene"])
        sets[tag] = dict(n=len(x), sha=digest(file), pixels=hash_array(x),
                         scenes=len(np.unique(row["scene"])),
                         changes=int((values["pred"] != row["pred"]).sum()))
        print(tag, sets[tag]["n"], sets[tag]["scenes"], "prediction changes", sets[tag]["changes"])

    for name, size in (("fit", I["train_n"]), ("dev", I["dev_n"])):
        x, row = normal(d, name, inv)
        check(len(x) == size and not set(row["scene"]) & scenes, "split")
        scenes.update(row["scene"])
        store(name, x, row)
        if name == "dev":
            for tag, altered in ordinary(x):
                store(tag, altered, row, False)
    write(OUT/"observations.json", dict(code=signature(), sets=sets, weight=archive.P["weight_sha"],
          torch=str(torch.__version__), device=torch.cuda.get_device_name()))


def observations():
    log = read(OUT/"observations.json")
    check(log["code"] == signature(), "changed input")
    result = {}
    for tag, info in log["sets"].items():
        path = OUT/(tag+".npz")
        check(digest(path) == info["sha"], tag)
        with np.load(path, allow_pickle=False) as v:
            result[tag] = dict(v)
    check(set(result) == {"fit", "dev", "brightness", "speckle"}, "normal groups")
    return result


if __name__ == "__main__":
    capture()
