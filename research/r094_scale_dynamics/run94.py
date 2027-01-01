"""Run the locked scale predictor on the same archived groups as r091."""
import time
import argparse

from scale94 import (np, torch, OUT, DEVICE, inputs, old, FIELDS, signature, check, load_scores,
                     write, read, digest, save, hash_array, P, N, Observe, Predict, score, calibrate)


def frozen():
    lock = read(OUT/"lock.json")
    check(signature(True) == lock["code"], "changed detector")
    for name, sha in lock["files"].items():
        check(digest(OUT/name) == sha, name)
    with np.load(OUT/"source.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["cal17"]), lock["cuts"])
    with np.load(OUT/"params.npz", allow_pickle=False) as f:
        par = dict(f)
    model = Predict().to(DEVICE)
    model.load_state_dict(torch.load(OUT/"predictor.pt", weights_only=True, map_location=DEVICE))
    return lock, model.eval().requires_grad_(False), par


def evaluate():
    check(not (OUT/"evaluation.json").exists(), "already evaluated")
    lock, net, par = frozen()
    link = dict(lock=digest(OUT/"lock.json"), reference=P["identity"])
    folder = OUT/"scores"
    folder.mkdir(exist_ok=True)
    observer, d = Observe(), old.reader()
    pace, groups = d.Pace(), {}
    for tag, x, meta in inputs.evaluation_inputs(d):
        file = folder/(tag+".npz")
        record = file.with_suffix(".json")
        ids = dict(**link, pixels=hash_array(x))
        if record.is_file():
            prev = read(record)
            check(ids == prev["identity"] and digest(file) == prev["sha"], tag)
            groups[tag] = prev
            continue
        start = time.monotonic()
        obs = observer.collect(x, pace)
        names, values = score(net, par, obs)
        check(names == lock["methods"], tag)
        np.testing.assert_array_equal(obs["choices"][:, -1], meta["pred"])
        elapsed = time.monotonic()-start
        np.savez_compressed(file, values=values, choices=obs["choices"], **{k: meta[k] for k in FIELDS})
        groups[tag] = dict(identity=ids, sha=digest(file), n=len(x), seconds=elapsed)
        write(record, groups[tag])
        print(tag, len(x), round(elapsed, 2), flush=True)
    write(OUT/"evaluation.json", dict(**link, groups=groups))


def report():
    from report91 import report as assess
    from inputs91 import indices, S
    lock, packs = load_scores(OUT)
    methods = lock["methods"]
    normal = packs["normal"]
    cutoff = indices(normal["values"], S["alpha"])
    rows = []
    for tag, r in packs.items():
        same = (r["choices"] == r["pred"][:, None]).all(1)
        recovered = (r["choices"] == r["label"][:, None]).any(1)
        for key in ("gru", "chord_md", "changing_class", "last_only", "no_history"):
            j = methods.index(f"{key}_{N:02}")
            hits = r["values"][:, j] > cutoff[j]
            fixed = r["values"][:, j] > lock["cuts"][j]
            row = dict(group=tag, method=key, n=len(same), unchanged=same.sum(),
                       unchanged_hits=(hits & same).sum(), unchanged_fixed=(fixed & same).sum(),
                       never_correct=(~recovered).sum(), never_correct_hits=(hits & ~recovered).sum(),
                       never_correct_fixed=(fixed & ~recovered).sum())
            rows.append(row)
    save(OUT/"unchanged.csv", rows)
    assess(OUT, P)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("evaluate", "report"))
    (evaluate if parser.parse_args().step == "evaluate" else report)()
