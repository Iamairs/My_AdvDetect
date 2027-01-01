"""Source splits, pretrained models and file identity for the cross-classifier pilot."""
import csv
import hashlib
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
R, S, A, M, C = (P[k] for k in ("runtime", "score", "sampler", "mstar", "cifar"))
DATASETS = ["mstar", "cifar10", "cifar100"]
DEVICE = R["device"]
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = str(R["threads"])
for f, sha in P["bind"].items():
    if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != sha:
        raise ValueError(f)
sys.path.insert(0, str(HERE.parent / "r071_active_probes"))
import base071 as old
from base071 import torch, np, check, read, write, hash_array, digest, paced
from advdetect.models import load_classifier
from advdetect.models.mstar import MstarClassifier
from advdetect.datasets.cifar import build_data, stratified_partition


def setup():
    old.setup(A["seed"])
    check(old.DEV == DEVICE and old.RUN["thermal"]["limit"] == R["thermal"], "runtime")
    check(old.OP["proj"] == dict(levels=A["levels"], draws=A["draws"], seed=A["seed_draws"],
                                 bins_per_unit=A["grid"]), "sampler")
    torch.set_num_threads(R["threads"])


def signature(*more):
    return {p: digest(HERE / p) for p in ("protocol.yaml", "common88.py", "sample88.py", *more)}


def save(file, rows):
    with (OUT / file).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scope(ds):
    check(ds in DATASETS, ds)
    return M if ds == "mstar" else C


def model_hash(ds, name):
    return M["targets"][name]["sha"] if ds == "mstar" else P[ds]["weights"][name]


def classify(ds, name, src):
    if ds == "mstar":
        path = ROOT / M["targets"][name]["checkpoint"]
    else:
        path = ROOT / src.cfg["paths"]["checkpoints"] / (name+".pt")
    check(digest(path) == model_hash(ds, name), name)
    if ds == "mstar":
        model = MstarClassifier(torch.load(path, map_location="cpu", weights_only=True))
        check(model.classes == src.d.manifest()["class_names"], "class order")
    else:
        cfg = src.cfg
        spec = dict(cfg["model"], arch=cfg["training"]["models"][name]["arch"], checkpoint=str(path))
        model, _ = load_classifier({"model": spec}, torch.device("cpu"))
    return model.eval().requires_grad_(False).to(DEVICE)


def select(y, n, seed):
    return np.sort(np.asarray(stratified_partition(y, n, seed)[0]))


def check_x(x, ds):
    shape = (1, 128, 128) if ds == "mstar" else (3, 32, 32)
    check(x.ndim == 4 and x.shape[1:] == shape and x.dtype == np.float32 and
          np.isfinite(x).all() and x.min() >= 0. and x.max() <= 1., "image range or dimensions")


class Source:
    """Use only normal data for training. Test selection is stratified without classifier outputs."""
    def __init__(self, ds):
        self.ds, self.spec = ds, scope(ds)
        self.d = old.source_data()
        self.pace = self.d.Pace()
        self.count = 10 if ds == "mstar" else P[ds]["classes"]
        self.batch = R["batch_mstar" if ds == "mstar" else "batch_cifar"]
        if ds == "mstar":
            check(self.d.P["manifest"] == M["manifest"], "MSTAR hash")
            rec = self.d.records()
            def scenes(tag):
                return np.array([a["parent_scene"] for a in rec[tag]])
            self.scenes = {k: scenes(k) for k in ("fit", "dev", "cal17", "normal")}
            all_scenes = [set(v) for v in self.scenes.values()]
            check(sum(map(len, all_scenes)) == len(set.union(*all_scenes)), "MSTAR scene leakage")
            self.ids = {k: np.arange(len(rec[k])) for k in ("fit", "dev", "cal17")}
            groups = np.random.default_rng(self.d.P["fold_seed"]).permutation(np.unique(self.scenes["normal"]))
            self.ids["normal"] = np.flatnonzero(np.isin(self.scenes["normal"], np.array_split(groups, 3)[M["fold"]]))
            check(len(self.ids["normal"]) == M["normal"], "fold")
            self.identity = dict(manifest=M["manifest"], fold=M["fold"])
        else:
            cfg = P[ds]
            path = ROOT / cfg["benchmark"] / "config.yaml"
            check(digest(path) == cfg["config_sha"], "CIFAR config")
            self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            check(self.cfg["dataset"]["name"] == ds and not self.cfg["dataset"]["download"], "dataset")
            self.base = ROOT / self.cfg["paths"]["output"]
            splits = self.base / "splits.json"
            check(digest(splits) == cfg["splits_sha"], "split hash")
            orig = read(splits)
            self.data, self.manifest = build_data(self.cfg)
            check(orig["data_sha256"] == self.manifest["data_sha256"], "images")
            for k in self.data:
                check(orig["splits"][k]["sha256"] == self.manifest["splits"][k]["sha256"], k)
            self.train = self.data["fit"].source
            self.test = self.data["test"].source
            targets = np.array(self.train.targets)
            self.test_y = np.array(self.test.targets)
            seeds, tr = C["stratify_seeds"], A["rgb_training"]
            pool = np.array(self.data["fit"].indices)
            fit = pool[select(targets[pool], C["fit"], seeds["fit"])]
            selection = np.array(self.data["selection"].indices)
            self.ids = dict(fit=fit, sampler=fit[select(targets[fit], tr["fit"], seeds["sampler"])],
                            dev=selection[select(targets[selection], tr["dev"], seeds["dev"])],
                            cal17=np.asarray(self.data["calibration"].indices),
                            normal=select(self.test_y, C["test"], seeds["test"]))
            a, b, c = (set(self.ids[k]) for k in ("fit", "dev", "cal17"))
            check(not (a&b or b&c or a&c) and set(self.ids["sampler"]) <= a, "CIFAR split overlap")
            for y, n in ((targets[fit], C["fit"]), (self.test_y[self.ids["normal"]], C["test"])):
                check((np.bincount(y) == n//self.count).all(), "balanced subset")
            self.identity = dict(splits=cfg["splits_sha"], data=self.manifest["data_sha256"])
        check(len(self.ids["fit"]) == self.spec["fit"] and
              len(self.ids["cal17"]) == self.spec["calibration"], ds)
        self.identity.update(ids={k: hash_array(v.astype(np.int64)) for k, v in self.ids.items()})

    def images(self, key):
        ix = self.ids[key]
        if self.ds == "mstar":
            x = self.d.clean(key)[ix]
            y = self.d.labels(key)[ix]
            scenes = self.scenes[key][ix]
        else:
            source = self.test if key == "normal" else self.train
            x = np.ascontiguousarray(source.data[ix].transpose(0, 3, 1, 2), dtype=np.float32)/255.
            y = np.asarray(source.targets)[ix]
            scenes = ix.copy()
        check_x(x, self.ds)
        return x, dict(ids=ix, label=y, scene=scenes)


def cuts(v, calibrate=False):
    n = len(v)
    rank = int(np.ceil((n+1)*(1-S["alpha"]))) if calibrate else n-int(np.floor(n*S["alpha"]))
    return np.sort(v, axis=0)[rank-1]
