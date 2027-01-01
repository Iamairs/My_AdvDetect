"""Replay the normal diagnostic, including the final residual connection."""
from observe96 import (np, OUT, P, I, HERE, save, read, digest, observations, check)
from learn96 import (torch, Endpoint, standardized, metric)


def main():
    manifest = read(OUT/"review.json")
    check(digest(HERE/"learn96.py") == manifest["code"], "changed fitting program")
    for k, value in manifest["files"].items():
        check(digest(OUT/k) == value, k)
    packs = observations()
    data, par = standardized(packs)
    with np.load(OUT/"errors.npz", allow_pickle=False) as file:
        frozen = dict(file)
    for key in ("recurrent", "memoryless"):
        model = Endpoint()
        model.load_state_dict(torch.load(OUT/(key+".pt"), map_location="cpu", weights_only=True))
        model.eval().requires_grad_(False)
        for tag, (x, y) in data.items():
            if tag != "fit":
                actual = metric(y, *model(x, key == "recurrent"))["mse"].numpy()
                np.testing.assert_allclose(frozen[key+"_"+tag], actual, atol=1.e-6, rtol=1.e-5)
    # The last two blocks have the same resolution and share an identity shortcut.
    n = I["channels"][-1]
    check(n == I["target"], "width")
    bias = par["y_mu"]-par["observed_mu"][-n:]
    rows = []
    for tag, row in packs.items():
        if tag == "fit":
            continue
        last = row["observed"][:, -n:].astype(float)
        y = row["y"].astype(float)
        for key, guess in (("identity", last), ("identity_mean", last+bias)):
            raw = np.mean(np.square((y-guess)/par["y_sd"]), 1)
            rows.append(dict(group=tag, method=key, n=len(y), mse=raw.mean(), median=np.median(raw)))
        print(tag, "identity and mean", [round(r["mse"], 7) for r in rows[-2:]])
    save(OUT/"shortcut.csv", rows)
    for key in P["check"]["compare"]:
        e = frozen["recurrent_dev"][:, -1]-frozen[key+"_dev"][:, -1]
        print(key, "GRU predicts better on", (e < 0).sum(), "of", len(e))


if __name__ == "__main__":
    main()
