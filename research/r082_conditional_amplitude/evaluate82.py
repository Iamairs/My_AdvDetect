"""Read-only evaluation on original floating-point images and matched ResNet18 features."""
import hashlib
from model82 import (HERE, ROOT, P, OUT, S, np, archive, digest, check, read, write, blocks,
                     reader, score, indices, residuals, squared, locked, pack_pixels)

FIELDS = ("ids", "label", "scene", "pred")
GROUP = ROOT / P["transfer"]


def subset(pack, take):
    return {k: v[take] for k, v in pack.items()}


def direct(tag, d, images, inv, old, head):
    from base057 import load_group
    pack = archive.load(tag, inv, evaluation=True)
    archive.validate(pack, head)
    if tag == "normal":
        x = images
        np.testing.assert_array_equal(pack["ids"], np.arange(len(images)))
        np.testing.assert_array_equal(pack["label"], d.labels("normal"))
    else:
        x, meta = load_group(d, images, tag)
        for field in (*FIELDS, "fold", "success"):
            np.testing.assert_array_equal(pack[field], meta[field])
    b = pack_pixels(tag, x, pack, inv)
    take = pack["fold"] == S["fold"]
    if tag in P["direct"]:
        take &= pack["success"].astype(bool)
    available = int(take.sum())
    keep = take & np.isin(pack["ids"], old[tag+"_ids"])
    selected = subset(pack, keep)
    for field in FIELDS:
        np.testing.assert_array_equal(selected[field], old[tag+"_"+field])
    info = {k: inv["groups"][tag][k] for k in ("sha256", "pixels")}
    info.update(available=available, excluded=pack["ids"][take & ~keep].tolist())
    return selected, b[keep], info


def transfer_manifest(d):
    path, end = GROUP / "inputs.json", GROUP / "complete_without_storage.json"
    check(digest(path) == P["transfer_inputs"] and digest(end) == P["transfer_complete"], "r074")
    cfg, done = read(path), read(end)
    check(done["freeze"] == digest(path), "r074 input lock")
    for name in [P["model"], *P["sources"]]:
        src = cfg["inputs"][name]
        _, link = d.archive.inventory(name)
        check(link["checkpoint_sha256"] == src["sha"] and
              d.P["context"][name] == src["context"], "source identity")
        for tag in P["transfer_conditions"]:
            check(src["files"][tag] == link["cache_sha256"][tag], "image cache")
    return done["groups"][P["model"]]


def transfer(source, tag, d, images, manifest):
    key = source+"__"+tag
    path = GROUP / P["model"] / (key+".npz")
    meta = path.with_suffix(".json")
    check(digest(meta) == manifest[key], key)
    cfg = read(meta)
    check(cfg["freeze"] == P["transfer_inputs"] and cfg["target"] == P["model"]
          and cfg["tag"] == key and digest(path) == cfg["sha256"], key)
    # Only the unmodified image readout from the target is needed.
    with np.load(path, allow_pickle=False) as f:
        rows = {k: f[k] for k in (*FIELDS, "fold", "signed", "z")}
    np.testing.assert_array_equal(rows["z"].argmax(1), rows["pred"])
    raw, src, clean = d.cached(source, tag, images), d.subset(source, tag), d.subset(source, "normal")
    loc = {v:i for i, v in enumerate(src["ids"])}
    check(len(raw) == len(loc), "duplicate source ids")
    ii = np.array([loc[k] for k in rows["ids"]])
    for field in ("ids", "label", "scene", "fold"):
        np.testing.assert_array_equal(rows[field], src[field][ii])
        np.testing.assert_array_equal(rows[field], clean[field][rows["ids"]])
    check(np.all(src["success"][ii]) and np.all(src["pred"][ii] != rows["label"])
          and np.all(clean["pred"][rows["ids"]] == rows["label"]), "original source success")
    selected = np.ascontiguousarray(raw[ii])
    check(hashlib.sha256(selected).hexdigest() == cfg["pixels"], key+" pixels")
    take = rows["fold"] == S["fold"]
    return subset(rows, take), blocks(selected[take]), {k:cfg[k] for k in ("sha256", "pixels")}


def save_tag(tag, rows, b, info, par, base, seen, old=None):
    ids = rows["ids"]
    check(len(ids) > 0 and len(np.unique(ids)) == len(ids), tag)
    check(np.all(rows["fold"] == S["fold"]) and not set(rows["scene"]) & seen, "test scenes")
    if tag in ("external", "normal"):
        check(len(ids) == S[tag], "normal count")
    else:
        for field in ("scene", "label", "fold"):
            np.testing.assert_array_equal(rows[field], base[field][ids])
        check(np.all(base["pred"][ids] == rows["label"]) and
              np.all(rows["pred"] != rows["label"]), "wrong success subset")
    vals = score(b, rows, par)
    err0, change = residuals(b, rows["signed"], par)
    if old is not None:
        col = old["names"].tolist().index("md_signed")
        np.testing.assert_allclose(vals[:, -1], old[tag][:, col], atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(par["cut"][-1], old["cuts"][col], atol=1e-7)
    file = OUT / "scores" / (tag+".npz")
    np.savez_compressed(file, **{k: rows[k] for k in FIELDS}, blocks=b, signed=rows["signed"],
                        values=vals, change=squared(change), cross=2*(err0*change).sum(1))
    info.update(count=len(ids), scenes=len(np.unique(rows["scene"])), scores=digest(file))
    print(tag, len(ids), "med", np.round(np.median(vals[:, :3], 0), 6),
          "cal", (vals > par["cut"]).sum(0), "zero", int(sum(vals[:, 0] > 0)), flush=True)
    return info


def main():
    par = locked()
    (OUT / "scores").mkdir(exist_ok=True)
    previous = ROOT / P["previous"]
    check(digest(previous) == P["previous_sha"], "r080")
    d, inv = reader(), archive.inventory()
    images = d.clean("normal")
    base = archive.load("normal", inv, evaluation=True)
    head = archive.load("head", inv)
    with np.load(OUT / "source_scores.npz") as saved:
        seen = set(saved["source_scenes"])
    groups = {}
    with np.load(previous, allow_pickle=False) as old:
        for tag in ["normal", "external", *P["primary"],
                    *(k for k in P["direct"] if k not in P["primary"])]:
            rows, b, info = direct(tag, d, images, inv, old, head)
            groups[tag] = save_tag(tag, rows, b, info, par, base, seen, old)
            if tag in ("normal", "external"):
                x = score(b, rows, par)
                expected = [139, 57, 50, 425] if tag == "normal" else [363, 144, 93]
                np.testing.assert_array_equal((x > par["cut"]).sum(0)[:len(expected)], expected)
                check(int(sum(x[:, 0] > 0)) == (14 if tag == "normal" else 44), "zero cut")
            else:
                n = archive.P["valid_counts"][P["direct"].index(tag)]
                check(groups[tag]["count"] == n, tag)
    ref = transfer_manifest(d)
    for src in P["sources"]:
        for tag in P["transfer_conditions"]:
            rows, b, info = transfer(src, tag, d, images, ref)
            key = src+"__"+tag
            groups[key] = save_tag(key, rows, b, info, par, base, seen)
    write(OUT / "evaluation.json", dict(lock=digest(OUT / "lock.json"), groups=groups,
          code=digest(HERE / "evaluate82.py"), previous=P["previous_sha"],
          source_index=P["transfer_inputs"]))


if __name__ == "__main__":
    main()
