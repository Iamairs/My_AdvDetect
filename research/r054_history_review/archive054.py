"""Read saved scores only. Keep each evaluation's input order and normal counterpart."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
DIR = {k: ROOT / v for k, v in CFG["paths"].items()}
TAGS = CFG["six"] + CFG["supplement"]
MODEL = CFG["model"]
AUDIT = {}


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def load(path, expected=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(expected is None or digest == expected, path)
    AUDIT[path.relative_to(ROOT).as_posix()] = digest
    if path.suffix == ".csv":
        return list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8-sig"))
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def same(a, b, keys):
    for key in keys:
        require(np.array_equal(a[key], b[key]), f"order or identity mismatch: {key}")


def linked(run, tag, products, sub=""):
    base = DIR[run] / sub / tag
    path = base.with_suffix(".npz")
    meta = load(base.with_suffix(".json"))
    require(meta["weight"] == CFG["weight"] and meta.get("tag", meta.get("role")) == tag, path)
    if run == "r053":
        require(meta["sha256"] == products[path.relative_to(DIR[run]).as_posix()], path)
    return load(path, meta["sha256"])


def legacy(fixed, meta):
    """Earlier six conditions and two L2 conditions have different normal files."""
    binding = fixed["r039/binding.json"]
    saved = fixed["r041/comparator_inputs.json"]
    cfg = binding["config"]
    token = hashlib.sha256(
        json.dumps(binding, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    by_path = {
        k.replace(chr(92), "/").split("outputs/", 1)[-1]: v
        for k, v in binding["source_files"].items()
    }
    require(
        by_path[cfg["attack_root"].split("/", 1)[1] + "/binding.json"] == meta["supplement"],
        "supplemental image source",
    )
    standard = {tag: {} for tag in ["normal"] + CFG["six"]}
    for folder in cfg["models"][MODEL]["sources"]:
        base = ROOT / folder
        info = load(
            base / "evaluation_config.json",
            by_path[folder.split("/", 1)[1] + "/evaluation_config.json"],
        )
        require(
            info["checkpoint"]
            .replace(chr(92), "/")
            .endswith(meta["checkpoint"].replace(chr(92), "/")),
            "checkpoint in legacy scores",
        )
        for tag, row in standard.items():
            file = base / (("clean" if tag == "normal" else tag) + "_scores.npz")
            source = load(file, saved[str(file.relative_to(ROOT)).replace("/", chr(92))])
            if row:
                same(row, source, ["predictions"] + (["labels"] if tag == "normal" else []))
            require(not set(row).intersection(info["methods"]), "duplicate legacy method")
            row.update(source)
    extra = {}
    for tag in ["normal"] + CFG["supplement"]:
        batches = []
        for file in sorted((DIR["r039"] / MODEL / tag).glob("batch_*.npz")):
            batch = load(file.with_suffix(".json"))
            require(batch["binding_token"] == token, file)
            batches.append(load(file, batch["sha256"]))
        extra[tag] = {k: np.concatenate([row[k] for row in batches]) for k in batches[0]}
    return cfg["methods"], standard, extra


def collect():
    fixed = {}
    for name, digest in CFG["fixed"].items():
        run, file = name.split("/")
        fixed[name] = load(DIR[run] / file, digest)
    verify = fixed["r053/verification.json"]
    meta = fixed["r043/archive.json"]
    for key in ("weight", "dataset", "manifest"):
        require(verify[key] == CFG[key], key)
    require(
        (meta["model"], meta["weight"], meta["data"]) == (MODEL, CFG["weight"], CFG["manifest"]),
        "identity manifest",
    )
    identity = load(DIR["r043"] / "identity.npz", meta["identity"])
    old, standard, extra = legacy(fixed, meta)
    info = fixed["r041/resnet18_info.npz"]
    arrays = {
        run: fixed[f"{run}/{file}.npz"]
        for run, file in [
            ("r041", "resnet18_self"),
            ("r043", "scores"),
            ("r045", "resnet18_single"),
        ]
    }
    n = len(info["ids"])
    require(
        np.array_equal(arrays["r041"]["original"], arrays["r045"]["original"][:n]),
        "shared reference score order",
    )
    require(
        np.array_equal(
            standard["normal"]["labels"], identity["label"][: len(extra["normal"]["ids"])]
        ),
        "legacy class order",
    )
    require(
        np.array_equal(standard["normal"]["predictions"], extra["normal"]["predictions"]),
        "normal predictions",
    )
    require(
        np.array_equal(extra["normal"]["ids"], np.arange(len(extra["normal"]["ids"]))),
        "legacy normal IDs",
    )
    seen, records, scores, neg, quantized = 0, {}, {}, {}, {}
    calib = fixed["r043/calibration_scores.npz"][f'{CFG["fold"]}_feature_mse']
    limit = np.sort(calib)[int(np.ceil((len(calib) + 1) * (1 - CFG["archived_fpr"]))) - 1]
    all_fold = identity["fold"] == CFG["fold"]
    same(
        {"mse": arrays["r043"]["feature_mse"][all_fold] > limit},
        {"mse": arrays["r043"]["feature_mse_flag"][all_fold]},
        ["mse"],
    )
    for tag, details in meta["tags"].items():
        seq = slice(seen, seen + details["n"])
        seen = seq.stop
        if tag == "external":
            require(seq.start == n, "external offset")
            sel = all_fold[seq]
            ext = linked("r053", tag, verify["products"], "complete")
            require(
                {int(i): meta["classes"][i] for i in np.unique(ext["label"])}
                == CFG["external_classes"],
                "unseen vehicle classes",
            )
            same(
                ext,
                {k: a[seq][sel] for k, a in identity.items() if k not in ("w", "bias")},
                ["ids", "fold", "label", "scene", "pred"],
            )
            records[tag] = ext
            scores[tag] = {m: ext[m] for m in CFG["scores"]["r053"] + CFG["scores"]["r048"]}
            scores[tag]["feature_mse"] = arrays["r043"]["feature_mse"][seq][sel]
            continue
        cols = ["ids", "scene", "fold", "label", "success", "pred"]
        ident = {k: identity[k][seq] for k in cols}
        same(ident, {"ids": info["ids"][seq], "pred": info["order"][seq, 0]}, ["ids", "pred"])
        select = ident["fold"] == CFG["fold"]
        full = linked("r053", tag, verify["products"], "complete")
        same(full, {k: v[select] for k, v in ident.items()}, cols[:-1])
        require(np.array_equal(full["historical_pred"], ident["pred"][select]), tag)
        require(len(np.unique(full["ids"])) == select.sum(), f"{tag} repeated ID")
        l2 = tag in CFG["supplement"]
        previous = (extra if l2 else standard)[tag]
        order = previous["ids"] if l2 else np.arange(details["n"])
        require(np.array_equal(order, ident["ids"]), f"{tag} legacy order")
        full["old_pred"] = previous["predictions"][select]
        if not l2:
            require(np.array_equal(full["old_pred"], full["historical_pred"]), tag)
        records[tag] = full
        row = {m: previous[m][select] for m in old}
        for run in ("r041", "r043", "r045"):
            row.update({m: arrays[run][m][seq][select] for m in CFG["scores"][run]})
        for run in ("r046", "r047", "r048"):
            data = linked(run, tag, verify["products"])
            same(data, ident, cols)
            for key in CFG["scores"][run]:
                selected = data[key][select].astype(float)
                if run == "r046":
                    require(selected.shape == (select.sum(), 4), "projection draw count")
                    selected = selected.mean(axis=1)
                if run == "r048":
                    require(np.array_equal(selected, full[key]), f"{tag} r048 {key}")
                row[key] = selected
        row.update({m: full[m] for m in CFG["scores"]["r053"]})
        if l2 or tag == "normal":
            error = linked("r053", tag, verify["products"], "errors")
            same(error, full, ["ids"])
            row["disagreement"] = error["disagreement"]
        if l2:
            q = linked("r053", "q8_" + tag, verify["products"], "complete")
            same(q, full, ["ids", "label", "scene", "fold"])
            quantized[tag] = q["pred"] != q["label"]
        scores[tag] = row
        if tag == "normal":
            neg = {m: extra[tag][m][select] for m in old}
            require(np.array_equal(full["pred"], full["historical_pred"]), "normal equivalence")
    require(
        seen == len(identity["ids"]) and set(records) == {"normal", "external", *TAGS}, "coverage"
    )
    summary = source_table("complete/summary.csv", verify)
    cuts = {
        r["method"]: float(r["threshold"]) for r in summary if r["method"] in scores["external"]
    }
    cuts["feature_mse"] = float(limit)
    return records, scores, neg, quantized, cuts, verify


def source_table(name, verify):
    return load(DIR["r053"] / name, verify["products"][name])
