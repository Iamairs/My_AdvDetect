"""Freeze detection thresholds on source normals before reading the evaluation panel."""
import argparse
import time

from field98 import (P, N, OUT, torch, np, inputs, read, write, check, digest, old, archive,
                     normal, signature, calibrate, load_scores, FIELDS, save, hash_array)
from score98 import Detector


def verify(stamp, final):
    check(stamp["code"] == signature(final), "code signature")
    for name, sha in stamp["files"].items():
        check(sha == digest(OUT/name), name)
    with np.load(OUT/"params.npz", allow_pickle=False) as f:
        return dict(f)


def calibrate_source():
    check(not (OUT/"lock.json").exists(), "already locked")
    code = signature(True)
    training = read(OUT/"training.json")
    net = Detector(verify(training, False))
    d = old.reader()
    inv, pace, source = archive.inventory(), d.Pace(), {}
    visited = set(normal(d,"fit",inv)[1]["scene"])
    stats = {}
    for tag in ("dev","cal17"):
        x, meta = normal(d,tag,inv)
        check(not visited & set(meta["scene"]), "overlap")
        visited.update(meta["scene"])
        if tag == "dev":
            angle, raw_angle, trials = net.determine(x,pace)
        keys, obs = net.run(x,pace,angle,raw_angle)
        pred = obs["choices"]
        values = obs["values"]
        np.testing.assert_array_equal(pred[:,0], meta["pred"])
        np.testing.assert_array_equal(obs["byte_pred"], meta["pred"])
        np.testing.assert_allclose(values[:,keys.index("as_byte")],values[:,keys.index("mean_4")],
                                   rtol=.001,atol=.0001)
        agreement = (pred[:,1:2*N+1] == pred[:,:1]).mean(0)
        rms = np.median(values[:,keys.index("rms_actual")])
        clip = np.median(np.sqrt(values[:,keys.index("clipping")]))
        stats[tag] = dict(agreement=agreement.tolist(),rms=float(rms),clip=float(clip))
        print(tag, "agreement", agreement.round(4), "actual rms and clip", rms,clip)
        if tag == "dev":
            check(agreement.min() >= P["min_agree"] and rms >= P["min_rms255"], "stability")
            names, solo = net.run(x[:4],pace,angle,raw_angle,batch=1)
            check(keys == names, "single observation")
            np.testing.assert_allclose(values[:4],solo["values"],rtol=.002,atol=.0003)
            np.testing.assert_array_equal(pred[:4],solo["choices"])
        source[tag] = values
        source[tag+"_choices"] = pred
    np.savez_compressed(OUT/"source.npz", **source)
    files = {**training["files"], **{k: digest(OUT/k) for k in ("source.npz","training.json")}}
    check(code == signature(True), "code changed")
    write(OUT/"lock.json", dict(code=code, files=files, methods=keys, weight=training["weight"],
                                 cuts=calibrate(source["cal17"]).tolist(), stats=stats,angle=angle,raw_angle=raw_angle,trials=trials))


def frozen():
    lock = read(OUT/"lock.json")
    par = verify(lock, True)
    with np.load(OUT/"source.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["cal17"]),lock["cuts"])
    return lock, par


def evaluate():
    check(not (OUT/"evaluation.json").exists(), "already evaluated")
    lock, par = frozen()
    link = dict(lock=digest(OUT/"lock.json"), reference=P["reference"])
    folder = OUT/"scores"
    folder.mkdir(exist_ok=True)
    net, d = Detector(par), old.reader()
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
        names, obs = net.run(x, pace,lock['angle'],lock['raw_angle'])
        check(names == lock["methods"], tag)
        np.testing.assert_array_equal(obs["choices"][:, 0], meta["pred"])
        elapsed = time.monotonic() - start
        np.savez_compressed(file, **obs, **{k: meta[k] for k in FIELDS})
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
        pred = r["choices"][:,:1+2*N]
        keep = (pred == r["pred"][:, None]).all(1)
        wrong = (pred != r["label"][:, None]).all(1)
        for key in ("mean_4", "variable_center", "end_4", "md_signed", "as_byte", "raw_rotation", "linear"):
            j = lock["methods"].index(key)
            hits = r["values"][:, j] > cuts[j]
            rows.append(dict(group=tag, method=key, n=len(keep), same=keep.sum(),
                             byte_flips=(r["byte_pred"] != r["pred"]).sum(), hits=(hits & keep).sum(),
                             never_correct=wrong.sum(), still_wrong_hits=(hits & wrong).sum()))
    save(OUT/"agreement.csv", rows)
    assess(OUT, P)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choices = {"calibrate": calibrate_source, "evaluate": evaluate, "report": report}
    parser.add_argument("step", choices=choices)
    choices[parser.parse_args().step]()
