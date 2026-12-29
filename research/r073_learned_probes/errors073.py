"""自然错分对照。只读固定检测结果，不参与训练、校准和评分。"""

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from panels073 import SEEDS, locks, old, panel, save, b
from ops073 import HERE
from diagnose073 import margin

CFG = yaml.safe_load((HERE / "errors.yaml").read_text(encoding="utf-8"))


def concordance(x, y, match):
    """Each eligible input gets a single vote irrespective of its number of natural controls."""
    scale = match.sum(1)
    left = scale > 0
    if not left.any():
        return np.nan
    vote = (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])
    return float(((vote * match).sum(1)[left] / scale[left]).mean())


def compare(p, cuts):
    for reference in CFG["controls"]:
        q = p[reference]
        wrong = q["pred"] != q["label"]
        gap = margin(q)[wrong]
        target = q["pred"][wrong]
        for tag in old.DIRECT + sum(old.TRANSFER.values(), []):
            u = p[tag]
            b.check(np.all(u["pred"] != u["label"]), "success only")
            distance = np.abs(margin(u)[:, None] - gap[None, :])
            mask = (distance <= CFG["max_gap_difference"]) & (u["pred"][:, None] == target[None, :])
            eligible = mask.any(1)
            ref_used = mask.any(0)
            total = np.ones_like(mask)
            for key in CFG["methods"]:
                a, r = u[key], q[key][wrong]
                auc = old.auc(a, r)
                np.testing.assert_allclose(concordance(a, r, total), auc, rtol=0, atol=1e-12)
                yield dict(
                    group=tag,
                    reference=reference,
                    method=key,
                    n=len(a),
                    natural=len(r),
                    false_alarms=int((r > cuts[key]).sum()),
                    mean_auc=auc,
                    covered=int(eligible.sum()),
                    used=int(ref_used.sum()),
                    comparisons=int(mask.sum()),
                    conditional=concordance(a, r, mask),
                )


def main():
    pre = locks()
    p, cuts = panel(SEEDS[0])
    rows = list(compare(p, cuts[CFG["calibration"]]))
    b.check(locks() == pre, "no score change")
    frame = save(rows, "wrong_controls")
    print(frame[frame.method == "sensor_score_joint"].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
