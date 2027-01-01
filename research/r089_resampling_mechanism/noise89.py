"""Re-read the four r087 non-adversarial image conditions. Verify pixel identity before analysis."""
from observe89 import (P, PRIMARY, ROOT, OUT, DEST, DEVICE, np, torch, start, detector, Source, paced,
                       save, signature, check, write, digest, hash_array, read, measure)
from common88 import M
from capture056 import inputs


def main():
    start()
    prev = ROOT / M["previous"]
    check(digest(prev / "evaluation.json") == M["previous_eval"], prev)
    source = read(prev / "evaluation.json")["groups"]
    src = Source("mstar")
    det = detector(src, PRIMARY)
    folder = DEST / "mstar" / "controls"
    folder.mkdir(exist_ok=True)
    normal = src.d.clean("normal")
    cut = read(OUT / "mstar" / PRIMARY / "lock.json")["cutoffs"][0]
    specs = {}
    rows = []
    for condition in ("normal", "brightness", "speckle", "gaussian4", "noise_8"):
        x, info, _ = inputs(src.d, normal, condition)
        j = src.ids["normal"]
        selected = x[j]
        check(hash_array(selected) == source[condition]["pixels"], condition)
        if condition == "normal":
            with np.load(DEST / "mstar" / PRIMARY / "normal.npz") as f:
                data = dict(f)
        else:
            batches = []
            for batch in torch.from_numpy(selected).split(src.batch):
                with paced(src.pace):
                    batches.append(measure(det, batch.to(DEVICE)))
            data = {k: np.concatenate([d[k] for d in batches]) for k in batches[0]}
        path = prev / "scores" / (condition+".npz")
        check(digest(path) == source[condition]["sha"], condition)
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(j, f["ids"])
            np.testing.assert_array_equal(data["views"], f["views"])
        rec = dict(sample=condition, n=len(j), half_cos=np.median(data["half_cos"]),
                   score=np.median(data["main"]), held=np.median(data["held"]),
                   rms255=np.sqrt(np.median(data["pixels_total"]))*255, alarms=(data["main"] > cut).sum(),
                   fixed=np.mean(data["main"] > cut))
        rows.append(rec)
        file = folder / (condition+".npz")
        np.savez_compressed(file, half_cos=data["half_cos"], score=data["main"], held=data["held"], ids=j)
        specs[condition] = digest(file)
        print(condition, rec, flush=True)
    save("noise.csv", rows)
    write(folder / "noise.json", dict(code=signature("noise89.py"), prior=M["previous_eval"], files=specs,
          table=digest(DEST / "noise.csv")))


if __name__ == "__main__":
    main()
