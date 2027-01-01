"""How much block detail survives? Normal images only, checked against the previous masks."""
import yaml

from observe89 import (P, PRIMARY, HERE, DEST, DEVICE, np, torch, start, get, Source, paced, save,
                       signature, check, write, digest, read, checker, hash_array)
from controls89 import C, cells
from analysis89 import quantile50, resample

Q = yaml.safe_load((HERE / "checks.yaml").read_text(encoding="utf-8"))


@torch.inference_mode()
def detail(x, sampler, gen):
    v = sampler(x)
    c = cells(x[:, None])
    step = cells(v)[..., :1]-c[..., :1]
    lim = torch.minimum(c, 1.-c).amin(-1, keepdim=True)
    t = step.clamp(min=-lim, max=lim)
    sign = 2*torch.randint(0, 2, (len(t), 1, 1, t.size(3), t.size(4), 1), generator=gen, device=DEVICE)-1.
    hh = x.new_tensor(C["directions"]["diagonal"])
    # (a-b-c+d)/2 is one unit-norm Haar coefficient; adding t per pixel increments it by 2t.
    before = ((c*hh).sum(-1)*.5)*checker(x).unsqueeze(1)
    def per_view(v):
        return v.square().flatten(2).mean(2)
    mass = per_view(before).squeeze(1)
    answer = {"base": mass}
    for key, shift in (("actual", step), ("matched", t), ("random", t*sign)):
        d = 2*shift[..., 0]
        after = before + d
        power = per_view(after).mean(1)
        width = per_view(d).mean(1)
        dot = 2*(before*d).flatten(1).mean(1)
        torch.testing.assert_close(mass+width+dot, power, rtol=5.e-5, atol=2.e-10)
        answer[key+"_power_ratio"] = power/mass
        answer[key+"_relative_change"] = width/mass
        answer[key+"_cross_term"] = dot/mass
    torch.testing.assert_close(answer["matched_relative_change"], answer["random_relative_change"])
    return {k: v.cpu().numpy() for k, v in answer.items()}


def main():
    start()
    folder = DEST / "control"
    rows, estimates = [], []
    for ds in P["conditions"]:
        src = Source(ds)
        sampler, _ = get(src)
        x, info = src.images(C["group"])
        ix = np.sort(np.random.default_rng(C["seed"]).choice(len(x), C["count"], replace=False))
        gen = torch.Generator(device=DEVICE).manual_seed(Q["direction_seed"])
        batches = []
        for part in torch.from_numpy(x[ix]).split(src.batch):
            with paced(src.pace):
                batches.append(detail(part.to(DEVICE), sampler, gen))
        panel = {k: np.concatenate([a[k] for a in batches]) for k in batches[0]}
        orig = read(folder / "record.json")["files"][ds+"_"+PRIMARY+".npz"]
        check(orig["images"] == hash_array(x[ix]), "development images")
        for role in ("actual", "matched", "random"):
            metrics = {k: float(np.median(panel[role+"_"+k])) for k in ("power_ratio", "relative_change", "cross_term")}
            rows.append(dict(dataset=ds, type=role, n=len(ix), **metrics))
            print(ds, role, metrics, flush=True)
        for model in [PRIMARY] + ([P["comparator"]] if ds == "mstar" else []):
            prefix = ds+"_"+model
            with np.load(folder/(prefix+".npz")) as f, np.load(folder/(prefix+"_sign.npz")) as g:
                np.testing.assert_array_equal(f["ids"], info["ids"][ix])
                np.testing.assert_array_equal(g["ids"], f["ids"])
                a, b = f["diagonal_held"], g["diagonal_held"]
            chunks = []
            subset = {k: v[ix] for k, v in info.items()}
            for w in resample(ds, subset):
                chunks.append(quantile50(b, w)/quantile50(a, w))
            lo, hi = np.quantile(np.concatenate(chunks), [.025, .975])
            estimates.append(dict(dataset=ds, model=model, ratio=np.median(b)/np.median(a),
                                  low=lo, high=hi, n=len(ix), higher=(b > a).sum()))
    save("power.csv", rows)
    save("sign_intervals.csv", estimates)
    write(folder / "signal.json", dict(code=signature("signal89.py", "controls89.py", "analysis89.py", "checks.yaml"),
          reference=digest(folder / "sign.json"), output=digest(DEST / "power.csv"),
          intervals=digest(DEST / "sign_intervals.csv")))


if __name__ == "__main__":
    main()
