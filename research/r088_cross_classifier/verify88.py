"""Check single-image scoring against batch replay and a NumPy quadratic form."""
import sys

from common88 import (A, OUT, HERE, DATASETS, DEVICE, np, torch, check, digest, read, write,
                      setup, Source, paced, save)
from fit88 import Detector, get, validate
from evaluate88 import binding, load, frozen


def validate_artifacts():
    ref = digest(OUT / "report.json")
    for stem, filename in (("audit", None), ("intervals", "intervals.csv"), ("diagnose", None),
                           ("precision", "precision.csv"), ("tails", "tails.csv")):
        doc = read(OUT / (stem+".json"))
        check(doc["code"] == digest(HERE / (stem+"88.py")) and doc["report"] == ref, stem)
        if filename:
            check(digest(OUT/filename) == doc["table"], stem)
        if stem == "diagnose":
            for k, v in doc["tables"].items():
                check(digest(OUT / (k+".csv")) == v, k)
    folder = OUT / "fixed_source"
    paired, source = read(folder / "intervals.json"), read(folder / "results.json")
    check(paired["code"] == digest(HERE / "paired88.py") and paired["result"] == digest(folder/"results.json")
          and paired["table"] == digest(OUT / "transfer_pairs.csv"), "paired")
    check(source["report"] == ref and source["table"] == digest(OUT / "transfer.csv"), "transfer")
    for f, v in source["files"].items():
        info = folder / (f+".json")
        rec = read(info)
        check(digest(info) == v and digest(info.with_suffix(".npz")) == rec["sha"], f)
        for k, sha in rec["link"]["code"].items():
            check(digest(HERE / k) == sha, k)
    return ref


@torch.inference_mode()
def verify(src, name, sampler, sha, x):
    path = OUT / src.ds / name
    cfg = validate(src, name, sha)
    det = Detector(src, name, sampler)
    det.restore(path)
    normal, _ = load(path, "normal", binding(src.ds, name))
    expected = normal["values"][:len(x), 0]
    with np.load(path / "params.npz", allow_pickle=False) as z:
        mu, sd, inv = [z["h_"+k].astype(np.float32).astype(np.float64) for k in ("means", "sd", "precision")]
    per_image, predicted, manual = [], [], []
    for image in torch.from_numpy(x).split(1):
        with paced(src.pace):
            image = image.to(DEVICE)
            result = det.batch(image)
            per_image.append(float(result["values"][0, 0]))
            predicted.append(result["views"][0])
            all_images = torch.cat((image, sampler(image)[0]))
            forward = det.forward(all_images)
            h = forward["h"].cpu().numpy().astype(np.float64)
            pred = forward["z"].argmax(1).cpu().numpy()
            np.testing.assert_array_equal(pred, predicted[-1])
            r = h-mu[pred]
            delta = (r[0]-r[1:].sum(0)/A["draws"])/sd
            manual.append(float(delta @ inv @ delta/len(delta)))
    current, manual = np.array(per_image), np.array(manual)
    threshold = cfg["cutoffs"][0]
    # Forward kernels may differ by batch size; keep those measurements separate from formula checks.
    np.testing.assert_allclose(current, manual, rtol=2.e-4, atol=1.e-8)
    return dict(dataset=src.ds, target=name, n=len(x), view_changes=int((np.array(predicted) !=
                normal["views"][:len(x)]).sum()), fixed_changes=int(((expected > threshold) !=
                (current > threshold)).sum()), batch_abs=float(abs(expected-current).max()),
                batch_relative=float((abs(expected-current)/np.maximum(expected, 1.e-12)).max()),
                formula_relative=float((abs(manual-current)/np.maximum(manual, 1.e-12)).max()))


def main():
    setup()
    frozen()
    ref = validate_artifacts()
    if "--artifacts-only" in sys.argv:
        print("verified", ref)
        return
    rows = []
    for ds in DATASETS:
        src = Source(ds)
        sampler, sha = get(src)
        x = src.images("normal")[0][:8]
        for name in src.spec["targets"]:
            rows.append(verify(src, name, sampler, sha, x))
            print(rows[-1], flush=True)
    save("single.csv", rows)
    write(OUT / "single.json", dict(code=digest(HERE / "verify88.py"), report=ref, table=digest(OUT / "single.csv")))


if __name__ == "__main__":
    main()
