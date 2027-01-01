"""Offline explanation of frozen outputs. No optimization, updates or new attacks."""
import sys
import time
import csv
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
DEST = ROOT / P["output"]
sys.path.insert(0, str(ROOT / P["parent"]))
from common88 import (setup, np, torch, R, OUT, DEVICE, check, hash_array, read, write, digest,
                      Source, paced, check_x)
from fit88 import get, validate, Detector
from evaluate88 import Archive, binding, frozen, load
from sample88 import checker

PRIMARY = P["primary"]
K = P["draws"]


def start():
    setup()
    check(frozen() == P["frozen"] and digest(OUT / "report.json") == P["report"], "r088")
    DEST.mkdir(parents=True, exist_ok=True)


def save(file, rows):
    with (DEST / file).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signature(*more):
    return {k: digest(HERE / k) for k in ("protocol.yaml", "observe89.py", *more)}


def detector(src, name):
    net, sha = get(src)
    validate(src, name, sha)
    det = Detector(src, name, net)
    det.restore(OUT / src.ds / name)
    return det


def partition(im):
    # A fixed balanced split on the previously selected checkerboard sites.
    selected = checker(im)[0, 0].cpu().numpy()
    idx = np.flatnonzero(selected)
    group = np.zeros_like(selected)
    np.put(group, np.random.default_rng(P["split_seed"]).permutation(idx)[:len(idx)//2], True)
    check(2*group.sum() == selected.sum(), "partition")
    return torch.tensor(group, device=im.device).repeat_interleave(2, 0).repeat_interleave(2, 1)


def encode(det, views, stages=False):
    features = {}
    handles = []
    def hook(k):
        def record(m, x, y):
            features.setdefault(k, []).append(y)
        return record
    if stages and det.name == PRIMARY:
        for key in P["stages"]:
            mod = det.model.backbone.get_submodule(key)
            handles.append(mod.register_forward_hook(hook(key)))
    try:
        outs = [det.forward(t) for t in views.flatten(0, 1).split(R["max_forward"])]
    finally:
        for handle in handles:
            handle.remove()
    for k in ("h", "z"):
        features[k] = [r[k] for r in outs]
    return {k: torch.cat(parts).view(*views.shape[:2], -1) for k, parts in features.items()}


def difference(v):
    return v[:, 0] - v[:, 1:].mean(1)


def geom(v):
    v = v.flatten(2)
    d = v[:, :1]-v[:, 1:]
    return d.mean(1).square().mean(1), d.square().mean((1, 2))


def inner(det, a, b):
    sd, inv = det.params["h_sd"], det.params["h_precision"]
    return ((a / sd @ inv) * (b / sd)).mean(-1)


def cosine(det, a, b):
    return inner(det, a, b)/(inner(det, a, a)*inner(det, b, b)).sqrt().clamp_min(1.e-20)


def margin(z, ref):
    m = z.size(1)
    val = z.gather(2, ref[:, None].expand(-1, m, -1))
    return val[:, :, 0] - val[:, :, 1]


@torch.inference_mode()
def measure(det, images):
    copies = det.sampler(images)
    views = torch.cat([images[:, None], copies], dim=1)
    original = encode(det, views, True)
    h, z = original["h"], original.pop("z")
    pred = z.argmax(2)
    scores = det.scores(h, pred, "h")
    result = dict(views=pred, main=scores["within_md"], held=scores["held_md"], ordinary=scores["ordinary_md"])
    for k, obs in dict(pixels=views, **original).items():
        result[k+"_coherent"], result[k+"_total"] = geom(obs)
    del original
    d = h[:, :1]-h[:, 1:]
    copy_var = h[:, 1:]-h[:, 1:].mean(1, keepdim=True)
    result["copy_var"] = inner(det, copy_var, copy_var).sum(1)/(K-1)
    result["md_total"] = inner(det, d, d).mean(1)
    # Compute original top-two margin against the same two labels on all versions.
    ref = z[:, 0].topk(2, dim=-1).indices
    gap = margin(z, ref)
    result.update(gap=gap[:, 0], gap_drop=difference(gap), smaller=(gap[:, 1:] < gap[:, :1]).sum(1))
    mask = partition(images)
    a = torch.where(mask, copies, images[:, None])
    b = torch.where(mask, images[:, None], copies)
    check(torch.equal(torch.where(mask, a, b), copies), "not complementary")
    whole = difference(h)
    halves = []
    for sub in (a, b):
        # Each half reuses the original context and the original quantiles.
        subfeat = encode(det, sub)
        halves.append(h[:, 0]-subfeat["h"].mean(1))
    left, right = halves
    error = whole-left-right
    result.update(half_cos=cosine(det, left, right),
                  half_cos_raw=torch.nn.functional.cosine_similarity(left, right, dim=1),
                  half_a=inner(det, left, left), half_b=inner(det, right, right),
                  cross=2*inner(det, left, right), interaction=inner(det, error, error))
    return {k: v.cpu().numpy() for k, v in result.items()}


def grab(folder, ds, model, role, ids, scene, y, images, scores, pred, fn, det):
    path = folder / (role+".npz")
    meta = path.with_suffix(".json")
    link = dict(code=signature(), frozen=P["frozen"], ds=ds, model=model, role=role,
                pixels=hash_array(images), ids=hash_array(ids), parent=hash_array(scores))
    if not meta.exists():
        check_x(images, ds)
        t = time.perf_counter()
        records = []
        for part in torch.from_numpy(images).split(det.src.batch):
            with paced(det.src.pace):
                records.append(fn(det, part.to(DEVICE)))
        doc = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
        check(all(np.isfinite(v).all() for v in doc.values()), "non-finite")
        np.testing.assert_allclose(doc["main"], scores[:, 0], rtol=2.e-5, atol=1.e-8)
        np.testing.assert_allclose(doc["held"], scores[:, 1], rtol=2.e-5, atol=1.e-8)
        np.testing.assert_array_equal(doc["views"], pred)
        np.testing.assert_allclose(doc["md_total"], doc["held"]+(K-1)/K*doc["copy_var"], rtol=3.e-5, atol=1.e-8)
        np.savez_compressed(path, **doc, ids=ids, scene=scene, label=y)
        write(meta, dict(link=link, sha=digest(path), seconds=time.perf_counter()-t, peak=det.src.pace.maximum))
    rec = read(meta)
    check(rec["link"] == link and rec["sha"] == digest(path), path)
    with np.load(path, allow_pickle=False) as f:
        def med(k):
            return round(float(np.median(f[k])), 6)
        print(ds, model, role, len(ids), "held", med("held"), "copies", med("copy_var"),
              "cos", med("half_cos"), "raw", med("half_cos_raw"), "gap change", med("gap_drop"),
              "s", round(rec["seconds"], 1), flush=True)
    return rec["sha"]


def groups(src, archive, model):
    ds = src.ds
    path = OUT / ds / model
    tag = P["conditions"][ds]
    neg, info = load(path, "normal", binding(ds, model))
    x, keys = src.images("normal")
    check(hash_array(x) == info["pixels"], ds)
    pos, rec = load(path, tag, binding(ds, model))
    a, keys, _ = archive.load(model, tag)
    check(hash_array(a) == rec["pixels"], tag)
    np.testing.assert_array_equal(keys["ids"], pos["ids"])
    keep = pos["valid"]
    if model == P["transfer"]:
        file = OUT / "fixed_source" / ds / model / (tag+".npz")
        aux = read(file.with_suffix(".json"))
        check(aux["link"]["frozen"] == P["frozen"] and aux["sha"] == digest(file), file)
        raw, keys, _ = archive.load(PRIMARY, tag)
        with np.load(file, allow_pickle=False) as saved:
            ip = np.searchsorted(keys["ids"], saved["ids"])
            np.testing.assert_array_equal(keys["ids"][ip], saved["ids"])
            check(hash_array(raw[ip]) == aux["input_pixels"], "transfer")
            transfer = (keys["ids"][ip], keys["scene"][ip], keys["label"][ip], raw[ip],
                        saved["values"], saved["views"])
    def subset(p, ix, arr):
        return p["ids"][ix], p["scene"][ix], p["label"][ix], arr[ix], p["values"][ix], p["views"][ix]
    # Keep the original r088 batching, then intersect all IDs during analysis.
    check(keep.all(), "expected complete PGD replay for the chosen classifier")
    yield "normal", subset(neg, neg["valid"], x)
    yield "direct", subset(pos, keep, a)
    if model == P["transfer"]:
        yield "transfer", transfer


def main():
    start()
    files = {}
    for ds in reversed(P["conditions"]):
        src = Source(ds)
        print("replaying original batches", ds, flush=True)
        archive = Archive(src)
        models = [PRIMARY] + ([P["comparator"], P["transfer"]] if ds == "mstar" else [])
        for name in models:
            det = detector(src, name)
            folder = DEST / ds / name
            folder.mkdir(exist_ok=True, parents=True)
            for role, data in groups(src, archive, name):
                files["/".join([ds, name, role])] = grab(folder, ds, name, role, *data, measure, det)
            del det
    write(DEST / "observations.json", dict(signature=signature(), files=files, frozen=P["frozen"]))


if __name__ == "__main__":
    main()
