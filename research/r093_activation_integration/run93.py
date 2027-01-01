"""One-model pilot: normal calibration first, archived attacks only after lock."""
import argparse
import time

from integrate93 import (P, OUT, prior, np, torch, check, digest, signature, write, read,
                         old, archive, flow, FIELDS, Circuit, calibrate, hash_array, normal,
                         evaluation_inputs, load_scores, save)


def fit():
    check(not (OUT / "lock.json").is_file(), "calibrated")
    OUT.mkdir(exist_ok=True, parents=True)
    d, inv = old.reader(), archive.inventory()
    pace = d.Pace()
    x, rows = normal(d, "fit", inv)
    params, inactive = Circuit().fit_scales(x, pace)
    print("inactive channels", inactive)
    _, st, _ = flow.trained()
    params.update(sd=st["deep_sd"], means=st["deep_means"], precision=st["deep_inv"])
    params.update({k: st[k] for k in ("signed_mu", "signed_sd", "signed_means", "signed_inv")})
    np.savez_compressed(OUT / "params.npz", **params)
    model = Circuit(params)
    previous = set(rows["scene"])
    for tag in ("dev", "cal17"):
        images, rows = normal(d, tag, inv)
        check(not set(rows["scene"]) & previous, tag)
        previous.update(rows["scene"])
        names, r = model.run(images, pace)
        np.testing.assert_array_equal(r["original_pred"], rows["pred"])
        np.savez_compressed(OUT/(tag+".npz"), **r)
        for field in ("rate_pred", "static_pred"):
            print(tag, field, "agreement", np.round((r[field] == rows["pred"][:, None]).mean(0), 3))
        print(tag, "median", [round(float(np.median(r["values"][:, names.index(k)])), 6)
                              for k in ("rate_01", "rate_16", "static_16")])
    files = {k: digest(OUT/k) for k in ("params.npz", "dev.npz", "cal17.npz")}
    write(OUT/"lock.json", dict(code=signature(), methods=names, files=files, inactive=inactive,
          cuts=calibrate(r["values"]).tolist(), weight=archive.P["weight_sha"],
          device=torch.cuda.get_device_name(), torch=str(torch.__version__)))


def frozen():
    lock = read(OUT/"lock.json")
    check(lock["code"] == signature(), "code changed")
    for p, sha in lock["files"].items():
        check(digest(OUT/p) == sha, p)
    with np.load(OUT/"cal17.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(calibrate(f["values"]), lock["cuts"])
    with np.load(OUT/"params.npz", allow_pickle=False) as z:
        return Circuit(dict(z)), lock


def evaluate():
    check(not (OUT/"evaluation.json").exists(), "evaluation complete")
    model, lock = frozen()
    d = old.reader()
    pace = d.Pace()
    folder = OUT/"scores"
    folder.mkdir(exist_ok=True)
    groups = {}
    link = dict(lock=digest(OUT/"lock.json"), reference=P["reference"])
    for tag, x, row in evaluation_inputs(d):
        path = folder/(tag+".npz")
        record = path.with_suffix(".json")
        identity = dict(**link, pixels=hash_array(x))
        if record.is_file():
            existing = read(record)
            check(existing["link"] == identity and existing["sha"] == digest(path), tag)
            groups[tag] = existing
            continue
        start = time.monotonic()
        names, r = model.run(x, pace)
        elapsed = time.monotonic()-start
        check(names == lock["methods"], tag)
        np.testing.assert_array_equal(r["original_pred"], row["pred"])
        np.savez_compressed(path, **r, **{k: row[k] for k in FIELDS})
        groups[tag] = dict(link=identity, sha=digest(path), n=len(x), seconds=elapsed,
                           peak_temp=getattr(pace, "peak", None))
        write(record, groups[tag])
        print(tag, len(x), "seconds", round(elapsed, 2))
    write(OUT/"evaluation.json", dict(**link, groups=groups))


def report():
    from report91 import report as assess
    lock, data = load_scores(OUT)
    names, rows = lock["methods"], []
    for tag, r in data.items():
        for key, times in (("rate", range(1, P["steps"]+1)), ("static", P["static"])):
            for i, t in enumerate(times):
                pred = r[key+"_pred"][:, i]
                j = names.index(f"{key}_{t:02}")
                h = r["values"][:, j] > lock["cuts"][j]
                same = pred == r["pred"]
                rows.append(dict(group=tag, method=key, step=t, n=len(h), same=same.sum(),
                                 correct=(pred == r["label"]).sum(), fixed_hit=h.sum(),
                                 same_fixed_hit=(h & same).sum()))
    save(OUT/"agreement.csv", rows)
    assess(OUT, P)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"fit": fit, "evaluate": evaluate, "report": report}
    parser.add_argument("step", choices=actions)
    actions[parser.parse_args().step]()
