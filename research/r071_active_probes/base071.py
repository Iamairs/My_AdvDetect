"""Read-only MSTAR pilot. Only image files and parent scenes define the split."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / P["output"]
S, T, OP, E, R, B = [P[k] for k in ("sampling", "training", "operations", "evaluation", "runtime", "baseline")]
READER = ROOT / P["reader"]
for name, sha in P["bind"].items():
    if hashlib.sha256((READER / name).read_bytes()).hexdigest() != sha:
        raise ValueError(name)
sys.path.insert(0, str(READER))
from base057 import (INFO, DEV, Local, check, read, write, hash_array, digest,
                     checked_model, validate, paced, RUN)

check((INFO["model"], INFO["weight"], INFO["digest"]) == (P["model"], P["weight"], P["manifest"]), "binding")
check(RUN["thermal"]["limit"] == R["thermal_limit"], "cooling")
EPS = R["eps"]


def setup(seed=None):
    seed = T["seeds"][0] if seed is None else seed
    torch.manual_seed(seed)
    torch.set_num_threads(R["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return seed


def source_data():
    # Do not call source() or context() here: all attack/success metadata stay out of the split.
    d = Local()
    check(d.P["manifest"] == P["manifest"], "dataset")
    check(d.manifest()["class_names"] == INFO["classes"], "class order")
    return d


def split(d):
    ans = {}
    rng = np.random.default_rng(S["seed"])
    for key in ("fit", "dev"):
        ans[key] = np.sort(rng.choice(len(d.records()[key]), S[key], replace=False))
    ans["cal17"] = np.arange(len(d.records()["cal17"]))
    scenes = np.array([r["parent_scene"] for r in d.records()["normal"]])
    perm = np.random.default_rng(d.P["fold_seed"]).permutation(np.unique(scenes))
    pilot = np.array_split(perm, 3)[S["fold"]]
    cal, test = np.split(rng.permutation(pilot), [S["cal_scenes"]])
    ans["cal"] = np.flatnonzero(np.isin(scenes, cal))
    ans["normal"] = np.flatnonzero(np.isin(scenes, test))
    check(len(ans["cal"]) + len(ans["normal"]) == 796 and len(pilot) == 157, "scope")
    return ans


def scenes(d, key, ids):
    name = "normal" if key == "cal" else key
    return np.array([d.records()[name][j]["parent_scene"] for j in ids])


def load_clean(d, key):
    ix = split(d)[key]
    name = "normal" if key == "cal" else key
    # Read just the required normal PNGs. r046 verifies all file identities.
    x = d.clean(name)[ix]
    validate(x)
    return torch.from_numpy(x).to(DEV), torch.from_numpy(d.labels(name)[ix]).to(DEV)


def manifest(d):
    ids = split(d)
    scene = {k: set(scenes(d, k, ix)) for k, ix in ids.items()}
    check(sum(map(len, scene.values())) == len(set.union(*scene.values())), "scene leakage")
    return {k: dict(n=len(ix), ids=ix.tolist(), scenes=sorted(scene[k])) for k, ix in ids.items()}


def centered(z):
    return z - z.mean(dim=-1, keepdim=True)


def energy(z):
    return z.square().mean(-1)


def net_features(model, x, maps=False):
    z, feats = model.forward_with_stages(x)
    if maps:
        return centered(z), feats[-1].flatten(1)
    return centered(z), feats[-1].mean((-1, -2))


def view_features(model, x, maps=False):
    """Batch views of an image without any interaction between inputs."""
    batch, n = x.shape[:2]
    obs = [net_features(model, a, maps) for a in x.flatten(0, 1).split(R["views"])]
    return tuple(torch.cat(a).reshape(batch, n, -1) for a in zip(*obs))


def train_sign():
    return {k: digest(HERE / k) for k in ("base071.py", "protocol.yaml", "probes071.py", "fit071.py")}


def score_sign():
    return dict(train_sign(), **{k: digest(HERE / k) for k in ("score071.py", "stages071.py")})


def seed_dir(seed):
    check(seed in T["seeds"], "seed outside protocol")
    return OUT / str(seed)


if __name__ == "__main__":
    setup()
    d = source_data()
    m = manifest(d)
    print({k: (v["n"], len(v["scenes"])) for k, v in m.items()})
    model = checked_model()
    x, y = load_clean(d, "dev")
    z, feats = model.forward_with_stages(x[:4])
    print(INFO["data"], torch.__version__, torch.cuda.get_device_name(), [list(h.shape) for h in feats])
    print("input", x.amin().item(), x.amax().item(), x.mean().item(), x.std().item())
    print("labels", y[:4].tolist(), "prediction", z.argmax(1).tolist(), "RMS", centered(z).square().mean().sqrt().item())
    print("clean manifest", hash_array(x.cpu().numpy()))
