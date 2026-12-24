"""Join the four audits by original image identity; never infer a split from row order."""

import numpy as np
from settings import (
    DATA,
    LEVELS,
    OPT,
    OUT,
    P,
    PLAN,
    REF,
    SUP,
    TAGS,
    bound_pack,
    capture_identity,
    checked,
    ext_records,
    read_json,
    require,
    role_file,
    split,
    sha,
)
from common import verified
from decision import fold_array
from evaluate import inputs
from comparators import historical_l2


def get_arrays(name, roles, shifted):
    stamp = capture_identity(name)
    packs, audit = [], {}
    for tag in roles:
        label = ("shift_" if shifted else "") + tag
        path = role_file(name, label)
        meta = read_json(path.with_suffix(".json"))
        require(meta["source"] == stamp and meta["role"] == label and meta["model"] == name, path)
        require(meta["checkpoint"] == PLAN["models"][name]["checkpoint"], "model")
        z = bound_pack(path)
        require(len(z["logits"]) == roles[tag].stop - roles[tag].start, path)
        packs.append(z)
        audit[label] = meta["sha256"]
    return {k: np.concatenate([z[k] for z in packs]) for k in packs[0]}, audit


def crosscheck(name, old, ids, extra, x, raw, ev):
    meta = read_json(OUT / f"{name}_external_features.json")
    require(
        meta["external"] == OPT["digests"]["unseen_serials.json"]
        and meta["checkpoint"] == PLAN["models"][name]["checkpoint"],
        name,
    )
    views = bound_pack(OUT / f"{name}_views.npz")
    require(np.array_equal(views["ids"], ids), name)
    errors = {}
    for j, layer in enumerate(x):
        k = f"x{j}"
        prior = np.vstack((old[k], views[k], extra[k]))
        errors[k] = float(np.max(np.abs(layer - prior)))
        require(np.allclose(layer, prior, atol=OPT["audit_tolerance"], rtol=0), (name, k, errors))
    z = np.vstack((old["logits"], views["logits"], extra["logits"]))
    errors["logits"] = float(np.max(np.abs(raw["logits"] - z)))
    require(np.allclose(raw["logits"], z, atol=OPT["audit_tolerance"], rtol=0), "replay")
    require(np.array_equal(raw["logits"].argmax(1), z.argmax(1)), "identical decisions")
    # Check reference sensor metadata, which is not read from image filenames by the detector.
    manifest = read_json(checked(DATA / "conversion_manifest.json"))
    test = sorted(
        (r for r in manifest["records"] if r["model_split"] == "test"), key=lambda r: r["output"]
    )
    require([r["output"] for r in test] == old["paths"].tolist(), "filename order")
    require([r["parent_scene"] for r in test] == ev["scene"].tolist(), "parent scene")
    require(
        [manifest["class_to_index"][r["class"]] for r in test] == ev["label"].tolist(), "labels"
    )
    return errors


def collect(name, shifted=False):
    for f in ("metrics.csv", "external.csv", "方位子空间版本复核.csv"):
        checked(REF / f)
    src, bank, ev, keep, old = verified(name)
    _, scores, info, ids, roles, ok, success = inputs(name)
    ext = ext_records()
    require(len(ok) == OPT["normal_n"] and len(ext) == OPT["external_n"], name)
    require(np.array_equal(ids[roles["normal"]], np.arange(len(ok))), "clean indices")
    require(
        keep.sum() == OPT["bank_n"]
        and np.array_equal(src["train_logits"][keep].argmax(1), bank["groups"]),
        "bank membership",
    )
    for tag in P["supplementary"]:
        j = roles[tag]
        _, pred = historical_l2(name, tag, ids[j])
        with np.load(SUP.parent / name / (tag + "_scores.npz")) as f:
            require(
                np.array_equal(f["ids"], ids[j]) and np.array_equal(f["predictions"], pred), tag
            )
        success[j] &= pred != ev["label"][ids[j]]
    parts = split(ev["scene"])
    fold = fold_array(len(ok), parts)
    by_scene = dict(zip(ev["scene"], fold))
    require(all(by_scene[sc] == f for sc, f in zip(ev["scene"], fold)), "group split")
    require(all(by_scene[row["scene"]] == row["fold"] for row in ext), "held-out vehicles")
    require(not set(ev["scene"]) & set(src["train_scene"]), "bank overlap")
    context = dict(
        ids=ids,
        label=ev["label"][ids],
        az=ev["az"][ids],
        scene=ev["scene"][ids],
        fold=fold[ids],
        success=success,
        archived_pred=info["order"][:, 0],
    )
    if not shifted:
        extra = bound_pack(OUT / f"{name}_external_features.npz")
        roles["external"] = slice(len(ids), len(ids) + len(ext))
        for k, attr in (("fold", "fold"), ("az", "az"), ("scene", "scene"), ("label", "idx")):
            context[k] = np.concatenate((context[k], np.array([r[attr] for r in ext])))
        context["ids"] = np.r_[ids, np.arange(len(ext))]
        context["success"] = np.r_[success, np.zeros(len(ext), bool)]
        context["archived_pred"] = np.r_[context["archived_pred"], extra["logits"].argmax(1)]
    raw, audit = get_arrays(name, roles, shifted)
    order = np.argsort(-raw["logits"], kind="stable")[:, :2]
    context.update(
        pred=order[:, 0],
        role=np.concatenate([np.full(j.stop - j.start, tag) for tag, j in roles.items()]),
    )
    x_raw = [raw[k] for k in LEVELS[:3]]
    x = [(mat - bank[f"mean{j}"]) @ bank[f"proj{j}"] for j, mat in enumerate(x_raw)]
    reference = [src[f"train{j}"][keep] for j in range(3)]
    projected = [bank[f"lib{j}"] for j in range(3)]
    for j, mat in enumerate(reference):
        require(np.allclose((mat - bank[f"mean{j}"]) @ bank[f"proj{j}"], projected[j]), "bank")
    if not shifted:
        require(np.array_equal(context["pred"], context["archived_pred"]), "replay class")
        audit["max_error"] = crosscheck(name, old, ids, extra, x, raw, ev)
    return dict(
        raw=raw,
        x=x,
        x_raw=x_raw,
        bank=bank,
        reference=reference,
        projected=projected,
        bank_scene=src["train_scene"][keep],
        roles=roles,
        context=context,
        order=order,
        parts=parts,
        original=scores["original"],
        audit=audit,
    )
