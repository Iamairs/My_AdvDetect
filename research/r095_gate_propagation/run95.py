"""Normal-only configuration, locked evaluation and reporting in separate stages."""
import time
import argparse

from gate95 import (P, OUT, D, N, K, np, torch, inputs, read, write, check, digest, old,
                    archive, normal, signature, Gates, prepare, transform, score, calibrate,
                    load_scores, FIELDS, save, hash_array)


def fit():
    check(not (OUT/"lock.json").exists(), "already locked")
    OUT.mkdir(parents=True, exist_ok=True)
    code = signature()
    net, d = Gates(), old.reader()
    inv, pace = archive.inventory(), d.Pace()
    x, meta = normal(d, "dev", inv)
    record = []
    for amp in D["amp255"]:
        pred = net.run(x, pace, amp, only_labels=True)["choices"]
        np.testing.assert_array_equal(pred[:, 0], meta["pred"])
        agree = (pred[:, 1:] == pred[:, :1]).mean()
        print(amp, "dev agreement", agree)
        record.append(dict(amp=amp, agreement=agree))
        if agree >= D["min_dev_agreement"]:
            break
    else:
        raise ValueError("No permitted stimulus with sufficient normal stability")
    par = prepare()
    data = {}
    for tag in ("dev", "cal17"):
        images, info = normal(d, tag, inv)
        obs = net.run(images, pace, amp)
        np.testing.assert_array_equal(obs["choices"][:, 0], info["pred"])
        if tag == "dev":
            np.testing.assert_array_equal(obs["choices"], pred)
            par["units"] = transform(obs, par)[0].mean(0)
            check(np.min(par["units"]) > D["min_energy"], "empty layer")
            print("normal units", np.round(par["units"], 4))
        else:
            check(not set(meta["scene"]) & set(info["scene"]), "overlapping normal splits")
        names, data[tag] = score(obs, par)
        data[tag+"_pred"] = obs["choices"]
        print(tag, "energy medians", np.round(np.median(data[tag][:, [names.index(f"energy_{t:02}")
              for t in range(1, N+1)]], axis=0), 3))
    np.savez_compressed(OUT/"source.npz", **data)
    np.savez_compressed(OUT/"params.npz", **par)
    check(code == signature(), "training code")
    write(OUT/"lock.json", dict(code=code, dev=record, amplitude=amp, methods=names,
          cuts=calibrate(data["cal17"]).tolist(), device=torch.cuda.get_device_name(),
          weight=archive.P["weight_sha"], torch=str(torch.__version__),
          files={k: digest(OUT/k) for k in ("source.npz", "params.npz")}))


def frozen():
    lock = read(OUT/"lock.json")
    check(lock["code"] == signature(), "locked measurement")
    for k, sha in lock["files"].items():
        check(sha == digest(OUT/k), k)
    with np.load(OUT/"source.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["cal17"]), lock["cuts"])
    with np.load(OUT/"params.npz", allow_pickle=False) as f:
        return lock, dict(f)


def evaluate():
    check(not (OUT/"evaluation.json").exists(), "already evaluated")
    lock, par = frozen()
    link = dict(lock=digest(OUT/"lock.json"), reference=P["reference"])
    folder = OUT/"scores"
    folder.mkdir(exist_ok=True)
    net, d = Gates(), old.reader()
    pace, groups = d.Pace(), {}
    for tag, x, meta in inputs.evaluation_inputs(d):
        file = folder/(tag+".npz")
        path = file.with_suffix(".json")
        identity = dict(**link, pixels=hash_array(x))
        if path.is_file():
            prev = read(path)
            check(identity == prev["identity"] and digest(file) == prev["sha"], tag)
            groups[tag] = prev
            continue
        start = time.monotonic()
        obs = net.run(x, pace, lock["amplitude"])
        names, values = score(obs, par)
        check(names == lock["methods"], tag)
        np.testing.assert_array_equal(obs["choices"][:, 0], meta["pred"])
        elapsed = time.monotonic() - start
        np.savez_compressed(file, values=values, choices=obs["choices"], **{k: meta[k] for k in FIELDS})
        groups[tag] = dict(identity=identity, sha=digest(file), n=len(x), seconds=elapsed)
        write(path, groups[tag])
        print(tag, len(x), round(elapsed, 2))
    write(OUT/"evaluation.json", dict(**link, groups=groups))


def report():
    from report91 import report as assess
    from inputs91 import indices, S
    lock, data = load_scores(OUT)
    cuts = indices(data["normal"]["values"], S["alpha"])
    rows = []
    for tag, r in data.items():
        keep = (r["choices"] == r["pred"][:, None]).all(1)
        wrong = (r["choices"] != r["label"][:, None]).all(1)
        for key in ("energy_09", "drift_09", "flip_md", "md_deep"):
            j = lock["methods"].index(key)
            hits = r["values"][:, j] > cuts[j]
            rows.append(dict(group=tag, method=key, n=len(keep), same=keep.sum(), hits=(hits & keep).sum(),
                             never_correct=wrong.sum(), still_wrong_hits=(hits & wrong).sum()))
    save(OUT/"agreement.csv", rows)
    assess(OUT, P)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choices = {"fit": fit, "evaluate": evaluate, "report": report}
    parser.add_argument("step", choices=choices)
    choices[parser.parse_args().step]()
