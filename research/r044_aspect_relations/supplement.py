"""只补齐 r041 没有保存的右移 8/255 白化深层响应，抽查各层五中心均方。"""

import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from threadpoolctl import threadpool_limits

from extract import images, translate, load_net, read_images, external_images, capture
from settings import (
    OPT,
    HERE,
    PRIOR,
    DEST,
    MODELS,
    P,
    PLAN,
    LEVELS,
    SITES,
    CENTERS,
    TAGS,
    require,
    sha,
    json_write,
    bound_pack,
    role_file,
)
from common import verified
from extract_orbit import scan as orbit_scan

CHECKS = yaml.safe_load((HERE / "additional.yaml").read_text("utf8"))


def audit(net, taps, x, chosen, packet, device):
    """Independently slice a single reflected image and compute each center by indexing."""
    h, w = x.shape[-2:]
    p = F.pad(x, (2, 2, 2, 2), mode="reflect")
    values = {}
    for y, dx in SITES:
        v = p[:, :, 2 + y : 2 + y + h, 2 + dx : 2 + dx + w].contiguous()
        z, a = capture(net, taps, v.split(OPT["batch"]), device)
        values[(y, dx)] = [t.numpy().astype(float) for t in a] + [z.astype(float)]
    diffs = {}
    for i, level in enumerate(LEVELS):
        a = values[(0, 0)][i]
        err = np.abs(a - packet[level][chosen])
        require(err.max() <= OPT["audit_tolerance"], (level, "tap", err.max()))
        diffs[level] = float(err.max())
        out = []
        for y, dx in CENTERS:
            center = values[y, dx][i]
            delta = [center - values[y + b, dx + d][i] for b, d in CENTERS[1:]]
            residual = sum(delta) / 4
            if (y, dx) == (0, 0) and level == "late":
                v = np.mean(np.square(delta), axis=(0, 2))
                np.testing.assert_allclose(v, packet["first_late"][chosen], rtol=1e-5, atol=1e-8)
            if level == "logits":
                residual -= residual.mean(1, keepdims=True)
            out.append(np.square(residual).mean(1))
        expected = packet["energy_" + level][chosen]
        estimate = np.column_stack(out)
        np.testing.assert_allclose(estimate, expected, rtol=1e-5, atol=1e-8)
        diffs["energy_" + level] = float(np.abs(estimate - expected).max())
    return diffs


def run(name, normal, extra, device):
    start = time.monotonic()
    _, bank, ev, _, _ = verified(name)
    net, taps, cfg, binding = load_net(name, device)
    folder = DEST / name / "supplement"
    folder.mkdir(parents=True, exist_ok=True)
    identity = {
        p.name: sha(p)
        for p in (
            HERE / "supplement.py",
            HERE / "additional.yaml",
            HERE / "protocol.yaml",
            HERE / "extract.py",
            PRIOR / "extract_orbit.py",
            PRIOR / "orbit.py",
            PRIOR / "orbit.yaml",
        )
    }
    rng = np.random.default_rng(CHECKS["checks_seed"])
    audit_table = {}
    for tag in ["normal", *TAGS, "external"]:
        x = torch.from_numpy(images(tag, name, normal, extra, ev, cfg, binding))
        # Sample entire 16-row batches to preserve last-bit behavior of each architecture.
        batches = rng.choice(len(x) // OPT["batch"], CHECKS["checks_per_role"], replace=False)
        idx = (batches[:, None] * OPT["batch"] + np.arange(OPT["batch"])).ravel()
        for shifted in [False] if tag == "external" else [False, True]:
            label = ("shift_" if shifted else "") + tag
            path = role_file(name, label)
            packet = bound_pack(path)
            small = x[idx]
            if shifted:
                small = translate(small, *OPT["shift"])
            errors = audit(net, taps, small, idx, packet, device)
            audit_table[label] = dict(
                rows=len(idx), batches=batches.tolist(), errors=errors, source=sha(path)
            )
            if not (shifted and tag in P["secondary"]):
                continue
            # Reuse r041 extraction for the two historical controls. Do not fit thresholds here.
            chunks = [
                orbit_scan(net, taps[-1:], translate(v, *OPT["shift"]), device, bank["proj2"])
                for v in x.split(OPT["chunk"])
            ]
            result = {
                k: np.concatenate([piece[k] for piece in chunks])
                for k in ("deep", "output", "flips", "original", "raw")
            }
            require(np.array_equal(result["original"], packet["logits"].argmax(1)), tag)
            require(np.array_equal(result["flips"][:, 0], packet["vote"]), tag)
            np.testing.assert_allclose(
                result["raw"], packet["energy_late"][:, 0], atol=1e-8, rtol=1e-5
            )
            np.testing.assert_allclose(
                result["output"],
                packet["energy_logits"] * packet["logits"].shape[1],
                atol=1e-8,
                rtol=1e-5,
            )
            output = folder / (tag + ".npz")
            np.savez(output, **result)
            json_write(
                output.with_suffix(".json"),
                dict(
                    model=name,
                    role=label,
                    source=sha(path),
                    sha256=sha(output),
                    code=identity,
                    checkpoint=PLAN["models"][name]["checkpoint"],
                ),
            )
            print(
                name,
                tag,
                "shift reference verified",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    json_write(folder / "checks.json", dict(code=identity, taps=binding["taps"], audit=audit_table))
    print(name, len(audit_table), "role checks", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    chosen = sys.argv[1:] or MODELS
    require(set(chosen) <= set(MODELS), "model")
    with torch.inference_mode(), threadpool_limits(1, user_api="blas"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        normal = read_images()[-1]
        other = external_images()
        for model in chosen:
            run(model, normal, other, device)
