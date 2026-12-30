"""单独重算 512 张相对完整库的变化，按图像父场景配对重抽样。"""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

import audit075 as a
import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import measure075 as m
import score075 as sc
from base075 import E, TARGETS, check, digest, write

CFG = yaml.safe_load((b.HERE / "paired.yaml").read_text(encoding="utf-8"))
DEST = b.OUT / "paired"


def compare(clean, weights, pos, w_pos):
    # First row has unit multiplicity and must equal the published point estimate.
    order = np.argsort(clean)
    values = clean[order]
    hist = np.cumsum(weights[:, order], axis=1)
    total = hist[:, -1]
    # FPR budget is recomputed on the resampled ordinary images. Scores equal to the cutoff never fire.
    q = total - np.floor(total * E["rate"]).astype(int)
    threshold = values[np.argmax(hist >= q[:, None], axis=1)]
    cumulative = np.pad(hist, ((0, 0), (1, 0)))
    lo = np.searchsorted(values, pos, "left")
    hi = np.searchsorted(values, pos, "right")
    good = (cumulative[:, lo] + cumulative[:, hi]) * w_pos
    den = w_pos.sum(1)
    check(den.min() > 0, "sampled empty condition")
    area = 50 * good.sum(1) / (total * den)
    rate = 100 * ((pos[None, :] > threshold[:, None]) * w_pos).sum(1) / den
    # Expand the first random draw and compare against the standard library.
    index = 1
    naive = a.roc(np.repeat(pos, w_pos[index]), np.repeat(clean, weights[index]))
    np.testing.assert_allclose([area[index], rate[index]], naive, atol=1e-10, rtol=0)
    return np.column_stack([area, rate])


def main():
    token = digest(ev.LOCK)
    basis = cal.frozen()
    names = [t for t in TARGETS if sc.filename(t, "direct").with_suffix(".json").exists()]
    check(set(names) == set(TARGETS), "direct scores incomplete")
    scenes = sorted(set(ev.get(names[0], "normal", token)["scene"]))
    count = len(scenes)
    check(count == E["scenes"], "missing scene")
    rng = np.random.default_rng(CFG["seed"])
    repeat = rng.multinomial(count, np.full(count, 1 / count), size=CFG["draws"])
    weights = np.vstack([np.ones(count, int), repeat]).astype(np.int32)
    j = list(b.RULES).index(CFG["rule"])
    chosen = [i for i, x in enumerate(b.banks()) if x.n in (CFG["baseline"], CFG["subset"])]
    check(chosen[0] == 0 and len(chosen) == 1 + len(b.P["seeds"]), "contrast")
    rows = []
    sources = {}
    for t in TARGETS:
        panel = sc.get(t, "direct")
        sources[t] = digest(sc.filename(t, "direct"))
        y = panel.pop("normal")
        base = ev.get(t, "normal", token)
        check(scenes == sorted(set(base["scene"])), "different scene set")
        neg = weights[:, np.searchsorted(scenes, base["scene"])]
        for tag, x in panel.items():
            pos = weights[:, np.searchsorted(scenes, ev.get(t, tag, token)["scene"])]
            curves = []
            for i in chosen:
                v = compare(y[i, j], neg, x[i, j], pos)
                np.testing.assert_allclose(v[0], sc.metrics(x[i, j], y[i, j]), atol=1e-10, rtol=0)
                curves.append(v)
            changes = np.stack(curves[1:]) - curves[0]
            delta = changes.mean(axis=0)
            lo, hi = np.percentile(delta[1:], CFG["percentiles"], axis=0)
            for k, metric in enumerate(("AUROC", "TPR@5% FPR")):
                rows.append(
                    dict(
                        **m.key_names(t, tag),
                        target=t,
                        tag=tag,
                        metric=metric,
                        full=curves[0][0, k],
                        subset=delta[0, k] + curves[0][0, k],
                        delta=delta[0, k],
                        lo=lo[k],
                        hi=hi[k],
                        lower_banks=int((changes[:, 0, k] < 0).sum()),
                        repeats=len(changes),
                        scenes=count,
                        draws=len(repeat),
                    )
                )
        print(t, "checked", flush=True)
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / "512张相对完整库_直接攻击_场景重抽样.csv"
    result = pd.DataFrame(rows)
    file.write_bytes(m.csv_bytes(result))
    write(
        DEST / "checked.json",
        dict(
            code=b.signature("paired075.py", "paired.yaml", "measure075.py", "audit075.py"),
            basis=basis,
            inputs=token,
            scores=sources,
            sha256=digest(file),
        ),
    )
    print(
        result[result.metric == "TPR@5% FPR"][["target", "tag", "delta", "lo", "hi", "lower_banks"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    b.startup()
    with threadpool_limits(1, user_api="blas"):
        main()
