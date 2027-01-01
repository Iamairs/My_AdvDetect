"""Use the original normal-only weights and the r082 evaluation groups."""
import csv
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
sys.path.insert(0, str(HERE.parent / "r087_progressive_compression"))
import common87 as ae
from common87 import np, torch, S, digest, check, read, write, calibrate, indices
from evaluate83 import select, validate, DIRECT, FIELDS
from report82 import panels, summary_groups, auc

flow = ae.base
pc = flow.prev
old = pc.old
archive = pc.archive
CONTROLS = pc.P["controls"]
torch.set_num_threads(P["threads"])


def save(dest, rows):
    with dest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signature():
    return {f: digest(HERE / f) for f in ("protocol.yaml", "inputs91.py", "run91.py")}


def weights():
    models = []
    for key, mod, expected in zip((None, "flow", "full"), (pc, flow, ae), P["fit_hashes"], strict=True):
        check(digest(mod.OUT / "fit.json") == expected, str(mod.OUT))
        net, par, _ = mod.trained()
        models.append((net if key is None else net[key], par))
        if key == "flow":
            models.append((net["regression"], par))
    return models


def transferred():
    from evaluate82 import transfer_manifest, transfer
    from data058 import encode
    from base057 import INFO
    from advdetect.models.mstar import MstarResNet18
    d = old.reader()
    base = d.clean("normal")
    manifest = transfer_manifest(d)
    checkpoint = ROOT / INFO["checkpoint"].replace(chr(92), "/")
    check(digest(checkpoint) == INFO["weight"], "model identity")
    model = MstarResNet18(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    for src in old.P["sources"]:
        for tag in old.P["transfer_conditions"]:
            meta, pixels, _ = transfer(src, tag, d, base, manifest)
            idx = {k: j for j, k in enumerate(d.subset(src, tag)["ids"])}
            x = d.cached(src, tag, base)[[idx[i] for i in meta["ids"]]]
            np.testing.assert_allclose(old.blocks(x), pixels, atol=2e-7)
            blocks = [encode(model, v) for v in torch.from_numpy(x).split(pc.C["transfer_batch"])]
            meta.update({k: torch.cat([b[k] for b in blocks]).cpu().numpy() for k in blocks[0]})
            yield src + "__" + tag, meta


def checked_groups(scenes):
    file = old.OUT / "evaluation.json"
    check(digest(file) == pc.P["reference"], "r082 samples")
    ref = read(file)["groups"]
    inv = archive.inventory()
    head = archive.load("head", inv)
    base = pc.archived("normal", inv, head, evaluation=True)
    np.testing.assert_array_equal(base["ids"], np.arange(len(base["ids"])))
    seen = set()
    for tag in ("normal", "external", *CONTROLS, *DIRECT):
        x = select(tag, inv, head, ref)
        x["early"] = flow.early(tag, inv, x["ids"])
        validate(tag, x, base, ref, head, {"source_scenes": scenes})
        seen.add(tag)
        yield tag, x
    for tag, x in transferred():
        validate(tag, x, base, ref, head, {"source_scenes": scenes})
        seen.add(tag)
        yield tag, x
    check(seen == set(ref).union(CONTROLS), "evaluation groups")


def load_scores(dest):
    registry = read(dest / "evaluation.json")
    check(registry["lock"] == digest(dest / "lock.json"), "lock changed")
    lock = read(dest / "lock.json")
    scores = {}
    for tag, identity in registry["groups"].items():
        file = dest / "scores" / (tag + ".npz")
        check(digest(file) == identity["sha"], tag)
        with np.load(file, allow_pickle=False) as f:
            scores[tag] = dict(f)
    return lock, scores
