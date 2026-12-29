"""从原图抽查 L 和 M 的输入与单张判决，不影响拟合、统计量和阈值。"""

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import centre073 as L
import symmetry073 as M
from panels073 import old, save, b, SEEDS, ORIG, CHECKS
from ops073 import mirror
from evaluate073 import groups, matched
from ordinary073 import get_modules
from base057 import source


@torch.inference_mode()
def main():
    rules, freeze = M.freeze()
    archive = old.available(ORIG, False)
    d = source()
    pace = d.Pace()
    normal = d.clean("normal")
    net = b.checked_model()
    rows = []
    for seed in SEEDS:
        b.setup(seed)
        weights = get_modules(seed)
        sp, tp = L.files(seed)
        stats = torch.load(sp, map_location="cpu", weights_only=True)
        cut = {**b.read(tp)["limits"]["cal_main"], **rules[str(seed)]["cal_main"]}
        for tag in groups(seed):
            p = archive[tag]
            x, _ = matched(d, normal, tag, p)
            old_values = L.load(seed, tag)
            old_values.update(M.values({**M.cal.load(seed, tag), **M.h.read_result(seed, tag), **old_values}))
            ii = np.linspace(0, len(x) - 1, CHECKS["replay_first"], dtype=int)
            mid_check = 0
            for j in ii:
                with b.paced(pace):
                    single = torch.from_numpy(x[j : j + 1]).to(b.DEV)
                    obs = L.observe(single, net, weights)
                    h = L.tail(net, L.trunk(net, single))[0]
                    for k, m in weights.items():
                        filled = L.fill(single, m)
                        delta = (mirror(filled, m) - filled).abs().max().item()
                        mid_check = max(mid_check, delta)
                        b.check(delta < 1e-4, "fixed point")
                        obs[k + "_delta"] = L.tail(net, L.trunk(net, mirror(single, m)))[0] - h
                    parts = {k: u.cpu().numpy() for k, u in obs.items()}
                    parts.update(L.joined(parts, stats))
                    parts.update(M.values(parts))
                    b.check(parts["z"][0].argmax() == p["pred"][j], "class")
                    for k, z in cut.items():
                        np.testing.assert_allclose(
                            parts[k][0], old_values[k][j], rtol=5e-4, atol=1e-6, err_msg=k
                        )
                        b.check((parts[k][0] > z) == (old_values[k][j] > z), ("single alarm", tag, k))
            rows.append(
                dict(
                    seed=seed, group=tag, n=len(x), single=len(ii), readouts=len(cut), max_pixel_error=mid_check
                )
            )
        print(seed, pace.maximum, flush=True)
    b.check(M.freeze()[1] == freeze, "no changes")
    s = save(rows, "centre_replay")
    print(len(s), s.single.sum(), s.readouts.unique(), s.max_pixel_error.max(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
