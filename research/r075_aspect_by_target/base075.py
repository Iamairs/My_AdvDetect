"""冻结四个分类器，统一以 CPU FP32 提取参考图及校准图的三层特征。"""

from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
PREV = ROOT / P["previous"]
sys.path.insert(0, str(PREV))
import study072 as s  # noqa: E402
from study072 import f, check, digest, stamp, read, write  # noqa: E402
from advdetect.models.mstar import MstarClassifier  # noqa: E402

R = P["runtime"]
E = P["evaluation"]
TARGETS = P["targets"]
RULES = {k: s.Rule(*args) for k, args in P["rules"].items()}
FROZEN = OUT / "frozen.json"
NORMAL = OUT / "normal_inputs.json"


def startup():
    if sys.platform == "win32":
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(R["seed"])
    for name, sha in P["r072"].items():
        check(digest(PREV / name) == sha, name)
    check(digest(s.FROZEN) == P["frozen072"], "r072 source")
    check(P["projection"] == s.Q and all(s.A[k] == v for k, v in P["window"].items()), "scorer")
    check(P["sizes"] == [2334, *s.G["sizes"]] and P["seeds"] == s.G["seeds"], "subsets")
    check(E["direct"] == f.a.DIRECT and E["transfer"] == E["direct"][:6], "roles")
    check(R["device"] == "cpu" and R["dtype"] == "float32", "numerics")
    d = f.z.source_data()
    torch.set_num_threads(R["threads"])
    check(d.P["manifest"] == P["dataset"], "manifest")
    return d


def signature(*more):
    return {k: digest(HERE / k) for k in ("protocol.yaml", "base075.py", *more)}


def banks():
    return [b for b in s.banks() if b.family in ("full", "nested")]


def groups(target):
    return [*E["direct"], *(src + "__" + t for src in TARGETS if src != target for t in E["transfer"])]


def classifier(d, target):
    cfg, binding = d.archive.inventory(target)
    spec = TARGETS[target]
    parts = Path(cfg["checkpoint"].replace(chr(92), "/")).parts
    ck = (ROOT / Path(*parts[parts.index("outputs") :])).resolve()
    check(
        ck.is_relative_to(ROOT / "outputs") and digest(ck) == spec["sha"] == binding["checkpoint_sha256"],
        target,
    )
    check(binding["dataset_sha256"] == P["dataset"] and binding["taps"] == spec["taps"], "feature taps")
    model = (
        MstarClassifier(torch.load(ck, map_location="cpu", weights_only=True)).eval().requires_grad_(False)
    )
    check(model.classes == d.manifest()["class_names"], "label order")
    return s.l.Encoder(model.to(memory_format=torch.channels_last), spec["taps"]).eval()


@torch.inference_mode()
def capture(net, x, title):
    f.z.validate(x)
    batch = R["batch"]
    batches = []
    start = time.monotonic()
    for i in range(0, len(x), batch):
        part = torch.from_numpy(np.ascontiguousarray(x[i : i + batch]))
        n = len(part)
        if n < batch:
            part = torch.cat([part, part[-1:].expand(batch - n, -1, -1, -1)])
        logits, levels = net(part.contiguous(memory_format=torch.channels_last))
        batches.append([v[:n].numpy().copy() for v in [logits, *levels]])
        if (i + batch) % (batch * 32) == 0:
            print(stamp(), title, i + batch, "/", len(x), round(time.monotonic() - start, 1), "s", flush=True)
    output = [np.concatenate(col) for col in zip(*batches, strict=True)]
    check(len(output) == 4 and all(np.isfinite(q).all() and q.dtype == np.float32 for q in output), title)
    return dict(zip(("logits", "x0", "x1", "x2"), output, strict=True))


def path(target, tag):
    return OUT / "features" / target / (tag + ".npz")


def read_fit(target, tag):
    file = path(target, tag)
    return f.unpack(file, dict(target=target, tag=tag, code=signature(), checkpoint=TARGETS[target]["sha"]))


def verify_normal():
    meta = read(NORMAL)
    check(meta["code"] == signature() and list(meta["files"]) == list(TARGETS), "fit code")
    for target, records in meta["files"].items():
        check(list(records) == ["train", "cal"], "fit tags")
        for tag, sha in records.items():
            file = path(target, tag)
            check(
                digest(file.with_suffix(".json")) == sha
                and read(file.with_suffix(".json"))["sha256"] == digest(file),
                file,
            )
    return digest(NORMAL)


def prepare(d):
    if NORMAL.exists():
        print("Already checked", verify_normal())
        return
    check(not FROZEN.exists(), "frozen")
    f.lock()
    m = f.z.manifest(d)
    train = sorted(
        [r for r in d.manifest()["records"] if r["model_split"] == "train"], key=lambda r: r["output"]
    )
    cal = [d.records()["normal"][i] for i in m["cal"]["ids"]]
    hold = [d.records()["normal"][i] for i in m["normal"]["ids"]]
    check(
        (len(train), len(cal), len(hold), len(m["normal"]["scenes"]))
        == (2334, E["cal"], E["normal"], E["scenes"]),
        "split",
    )
    for field in ("png_sha256", "parent_scene"):
        sets = [set(r[field] for r in rows) for rows in (train, cal, hold)]
        check(sum(map(len, sets)) == len(set.union(*sets)), field)
    lookup = d.manifest()["class_to_index"]
    inputs = {}
    for tag, rows in (("train", train), ("cal", cal)):
        archived = f.get(tag)
        xx = s.l.ordinary_images(d, rows)
        sha = f.z.hash_array(xx)
        check(sha == read(f.where(tag).with_suffix(".json"))["pixels"], tag)
        y = np.array([lookup[r["class"]] for r in rows])
        scene = np.array([r["parent_scene"] for r in rows])
        ids = np.arange(len(rows)) if tag == "train" else np.array(m[tag]["ids"])
        if tag == "train":
            np.testing.assert_array_equal(archived["label"], y)
            np.testing.assert_array_equal(archived["scene"], scene)
        else:
            np.testing.assert_array_equal(archived["ids"], ids)
        inputs[tag] = (xx, sha, dict(label=y, az=archived["az"], scene=scene, ids=ids))
    files = {}
    for target in TARGETS:
        net = classifier(d, target)
        files[target] = {}
        for tag, (xx, sha, labels) in inputs.items():
            file = path(target, tag)
            info = dict(
                tag=tag, target=target, pixels=sha, checkpoint=TARGETS[target]["sha"], code=signature()
            )
            if not file.with_suffix(".json").exists():
                obs = capture(net, xx, target + " " + tag)
                f.pack(file, dict(**labels, **obs, pred=obs["logits"].argmax(1)), info)
            data = f.unpack(file, info)
            for field, v in labels.items():
                np.testing.assert_array_equal(data[field], v)
            files[target][tag] = digest(file.with_suffix(".json"))
            print(stamp(), target, tag, len(xx), [v.shape[1] for v in f.blocks(data)], flush=True)
        del net
    write(
        NORMAL,
        dict(
            code=signature(),
            files=files,
            split={k: m[k] for k in ["cal", "normal"]},
            torch=str(torch.__version__),
            numpy=np.__version__,
            at=stamp(),
        ),
    )
    print("Normal features", verify_normal(), flush=True)


if __name__ == "__main__":
    prepare(startup())
