"""Archive exact input versions, frozen decisions and exported summaries for r044."""

import argparse
from datetime import datetime
from importlib.metadata import version
import shutil
import subprocess

import yaml

from check_exports import verify_book, verify_html
from report import TITLE, WORKBOOK
from settings import (
    CFG,
    DATA,
    DEST,
    HERE,
    MODELS,
    OPT,
    OUT,
    P,
    PLAN,
    PRIOR,
    REF,
    ROOT,
    SUP,
    TAGS,
    capture_identity,
    checked,
    json_write,
    read_json,
    require,
    role_file,
    sha,
)
from assets import ARCHIVE, AUDIT, CACHE
from common import OLD

INDEX = DEST / "manifest.json"


def locate(path):
    if not path.is_relative_to(ROOT) and path.is_relative_to(ARCHIVE):
        return "@archive/" + path.relative_to(ARCHIVE).as_posix()
    return path.relative_to(ROOT).as_posix()


def vcs(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def verify(files):
    for name, digest in files.items():
        base = ARCHIVE if name.startswith("@archive/") else ROOT
        path = (base / name.removeprefix("@archive/")).resolve()
        require(base in path.parents and path.is_file() and sha(path) == digest, name)


def inventory(preflight):
    main = read_json(DEST / "verification.json")
    extra = read_json(DEST / "relative_verification.json")
    complete = set(extra["models"]) == set(MODELS)
    require(set(main["models"]) == set(MODELS), "main coverage")
    require(complete or preflight, "wait for all four verified models")
    require(sum(r["success"] for r in main["models"].values()) == OPT["total_success"], "total")
    book = verify_book(DEST / WORKBOOK)
    html = verify_html()
    inputs = {
        checked(DATA / "conversion_manifest.json"),
        checked(OUT / "unseen_serials.json"),
        *(checked(REF / key) for key in ("metrics.csv", "external.csv", "方位子空间版本复核.csv")),
        ROOT / P["source"],
        OLD / "checks.json",
        SUP,
        AUDIT / "frozen.json",
        PRIOR / "response.yaml",
        PRIOR / "extract_orbit.py",
    }
    source = {
        f for f in HERE.iterdir() if f.suffix in {".py", ".js", ".mjs", ".html", ".css", ".yaml"}
    }
    results = {
        *(f for f in DEST.glob("*.csv")),
        *(
            DEST / n
            for n in (
                "verification.json",
                "relative_verification.json",
                "relative_audit.json",
                "operating_verification.json",
                "scene_draws.npz",
                TITLE,
                WORKBOOK,
            )
        ),
    }
    prior = yaml.safe_load((ROOT / CFG["original_config"]).read_text("utf-8"))
    transforms = yaml.safe_load((HERE / "normal_checks.yaml").read_text("utf-8"))["conditions"]
    models = {}
    expected = {AUDIT / "frozen.json": CFG["freeze_hash"]}
    for name in MODELS:
        cfg = PLAN["models"][name]
        root = DEST / name
        spec = prior["models"][name]
        binding = ROOT / prior["output_dir"] / (name + "_binding.json")
        cache = read_json(binding)["cache_sha256"]
        stage = ROOT / spec["benchmark"] / spec["stage"] / "evaluation_config.json"
        ckpt = ROOT / read_json(stage)["checkpoint"]
        expected[ckpt] = cfg["checkpoint"]
        expected[CACHE / f"{name}_normal.npz"] = cfg["data_hash"]
        expected[CACHE / f"{name}_frozen.npz"] = cfg["file_hash"]
        inputs.update(
            [
                binding,
                stage,
                ckpt,
                CACHE / f"{name}_normal.npz",
                CACHE / f"{name}_frozen.npz",
                CACHE / f"{name}_evaluation.npz",
            ]
        )
        ident = capture_identity(name)
        inputs.update(ROOT / k for k in ident)
        results.update(
            f
            for f in root.iterdir()
            if f.suffix in {".npz", ".csv", ".json"} and f.name != "before_additional.csv"
        )
        results.update((root / "supplement").glob("*.*"))
        roles = ["normal", "external", *TAGS, "shift_normal", *["shift_" + tag for tag in TAGS]]
        for key in [*roles, *transforms]:
            path = (root / "normal" / (key + ".npz")) if key in transforms else role_file(name, key)
            meta = read_json(path.with_suffix(".json"))
            require(meta["model"] == name and meta["checkpoint"] == cfg["checkpoint"], path)
            if key in roles:
                require(meta["role"] == key and meta["source"] == ident, path)
            else:
                require(meta["condition"] == key, path)
            if name in extra["models"]:
                rpath = root / "relative_peak" / (key + ".npz")
                check = read_json(rpath.with_suffix(".json"))
                require(
                    check["source"] == meta["sha256"]
                    and check["model"] == name
                    and check["role"] == key
                    and check["checkpoint"] == cfg["checkpoint"],
                    rpath,
                )
                results.update([rpath, rpath.with_suffix(".json")])
            results.update([path, path.with_suffix(".json")])
        first = read_json(role_file(name, "normal").with_suffix(".json"))
        models[name] = {
            "checkpoint": cfg["checkpoint"],
            "taps": first["taps"],
            "train_normal": cfg["data_hash"],
            "frozen": cfg["file_hash"],
            "cache": {k: cache[k] for k in TAGS if k not in P["supplementary"]},
            "python": first["python"],
            "torch": first["torch"],
            "device": first["device"],
            "main": main["models"][name],
            "shift": main["shift"][name],
            "additional": extra["models"].get(name),
        }
    configs = []
    for path in sorted(inputs | source):
        if path.suffix == ".yaml":
            target = DEST / "configs" / path.relative_to(ROOT / "research")
            configs.append((path, target))
    data = {locate(p): sha(p) for p in sorted(source | inputs | results)}
    for path, expected_hash in expected.items():
        require(data[locate(path)] == expected_hash, path)
    for f in results:
        if f.suffix == ".json" and f.with_suffix(".npz") in results:
            require(read_json(f)["sha256"] == data[locate(f.with_suffix(".npz"))], f)
    for path, target in configs:
        data[locate(target)] = data[locate(path)]
    head = vcs("rev-parse", "HEAD")
    manifest = dict(
        generated=datetime.now().astimezone().isoformat(timespec="seconds"),
        scope="MSTAR 探索性检测验证。既有缓存、冻结分类器，单独列出事后分析。",
        source_commit=head,
        source_changes=vcs("status", "--porcelain", "--", locate(HERE)),
        versions={k: version(k) for k in ["numpy", "scipy", "pandas", "scikit-learn", "PyYAML"]},
        models=models,
        report={"html": html, "workbook": book},
        protocol=OPT,
        summary=main["summary"],
        extra=extra["summary"],
        aliases={"@archive": locate(ROOT / P["source"]) + " 中 archive 指定的既有冻结目录"},
        configs={locate(p): locate(t) for p, t in configs},
        sha256=data,
    )
    return manifest, configs


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true", help="no writes, allow partial addendum")
    group.add_argument(
        "--check", action="store_true", help="check existing manifest without writes"
    )
    args = parser.parse_args()
    if args.check:
        meta = read_json(INDEX)
        verify(meta["sha256"])
        print("Verified", len(meta["sha256"]), "files from", meta["source_commit"])
        return
    meta, configs = inventory(args.preflight)
    print(
        "Models",
        len(meta["models"]),
        "sheets",
        meta["report"]["workbook"]["sheets"],
        "configs",
        len(configs),
        "files",
        len(meta["sha256"]),
    )
    if args.preflight:
        return
    for src, dst in configs:
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
        require(sha(dst) == meta["sha256"][locate(dst)], dst)
    temp = INDEX.with_suffix(".tmp")
    json_write(temp, meta)
    temp.replace(INDEX)
    print(locate(INDEX), sha(INDEX))


if __name__ == "__main__":
    main()
