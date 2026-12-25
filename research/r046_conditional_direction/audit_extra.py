"""Cross-check auxiliary experiments without consulting the detector's threshold helper."""

import numpy as np

from verify import frame, point
from capture import scores_for, Q8
from study import OUT, MODELS, TAGS, P, read_pack, require, write
from sensitivity import get, LEVEL


def value(a, method):
    if method == "standard":
        z = a["standard"].astype(float).mean(axis=1)
    elif method == "proj":
        z = a["proj"].astype(float).mean(axis=1)
    else:
        raise KeyError(method)
    return z


def threshold(a, k):
    return np.array([point(value(a, k)[a["fold"] == j]) for j in (1, 2, 0)])


def check_offset(name):
    cells = frame("offset_cells").query("model == @name").set_index(["method", "role"])
    a = scores_for(name, "normal")
    data = {k: scores_for(name, k) for k in cells.index.get_level_values("role").unique()}
    count = 0
    for method, centered, scale in [("predicted", True, True), ("global", False, True),
                                     ("raw_predicted", True, False)]:
        def residual(x):
            z = x["signed"].astype(float)
            return z / np.sqrt(x["slope"].astype(float)) if scale else z
        fit = residual(a)
        alarms = {k: 0 for k in data}
        for f, cal, train in [(0,1,2), (1,2,0), (2,0,1)]:
            m = a["fold"] == train
            ix = a["den_pred"][m].ravel()
            den = np.bincount(ix, minlength=10)
            base = np.full(10, fit[m].mean())
            if centered:
                np.divide(np.bincount(ix, fit[m].ravel(), minlength=10), den,
                          out=base, where=den>0)
            z = np.square(fit - base[a["den_pred"]]).mean(1)
            c = point(z[a["fold"] == cal])
            for k, x in data.items():
                mask = x["fold"] == f
                if k in TAGS or k.startswith(Q8):
                    mask &= x["success"]
                if k.startswith(Q8):
                    mask &= x["pred"] != x["label"]
                calc = residual(x) - base[x["den_pred"]]
                alarms[k] += int((np.square(calc[mask]).mean(1) > c).sum())
        for k, n in alarms.items():
            require(n == cells.loc[(method,k), "alarms"], (name, k, method, "offset"))
            count += 1
    return count


def check_level(name):
    a = read_pack(*get(name, "normal"))
    records = frame("secondary_metrics").query("model == @name").set_index(["tag", "method"])
    count = 0
    for tag in TAGS:
        x = read_pack(*get(name, tag))
        main = scores_for(name, tag)
        for key in ("pred", "label", "ids", "fold", "success", "logits"):
            require(np.array_equal(x[key], main[key]), (name, tag, key))
        projected = x["signed"].astype(float)**2
        projected[x["grad"] <= 1e-12] = 0
        expected = projected / ((LEVEL/255)**2 * x["slope"].astype(float).clip(min=1e-4))
        np.testing.assert_allclose(expected, x["standard"], atol=2e-8, rtol=2e-6)
        for k in ("proj", "standard"):
            flag = value(x, k) > threshold(a, k)[x["fold"]]
            hit = flag & x["success"]
            require(hit.sum() == records.loc[(tag,k),"alarms"], (name,tag,k))
            count += 1
    return count


def check_repeat(name):
    a = scores_for(name, "normal")
    measures = frame("repeats").query("model == @name and method == 'standard'")
    count = 0
    for row in measures.itertuples():
        x = scores_for(name, row.tag)
        k = row.draws
        z = a["standard"][:, :k].astype(float).mean(1)
        c = np.array([point(z[a["fold"] == j]) for j in (1,2,0)])
        flagged = x["standard"][:, :k].astype(float).mean(1) > c[x["fold"]]
        if row.tag in TAGS:
            flagged = flagged[x["success"]]
        require(flagged.sum() == row.alarms and len(flagged) == row.n, row)
        count += 1
    return count


def check_controls(name):
    a = scores_for(name, "normal")
    independent = frame("independent").query("model == @name and method == 'standard'")
    transfer = frame("transfer").query("model == @name and method == 'standard'")
    m = frame("mechanism").query("model == @name and group == 'all'")
    count = 0
    for row in independent.itertuples():
        x = scores_for(name, row.tag)
        alt = read_pack(OUT / "diagnostics/independent" / name / (row.tag + ".npz"))
        idx = alt["sel"]
        c = threshold(a, "standard")[x["fold"][idx]]
        flagged = value(x,"standard")[idx] > c
        second = value(alt,"standard") > c
        require((flagged ^ second).sum() == row.switches, row)
        count += 1
    for row in transfer.itertuples():
        x = read_pack(OUT / "diagnostics/transfer" / f"{row.source}_to_{name}" / (row.tag + ".npz"))
        ref = scores_for(row.source, row.tag)
        ids = x["ids"]
        require(np.array_equal(ref["ids"], ids), "pair")
        clean = a["pred"][ids] == a["label"][ids]
        mask = clean & ref["success"] & (x["pred"] != a["label"][ids])
        flag = value(x,"standard") > threshold(a, "standard")[a["fold"][ids]]
        require(mask.sum() == row.joint and flag[mask].sum() == row.joint_hits, row)
        count += 1
    for row in m.itertuples():
        x = read_pack(OUT / "diagnostics/mechanism" / name / (row.tag + ".npz"))
        np.testing.assert_allclose(x["residual"], x["background"] + x["actual"] - x["passed"],
                                   rtol=1e-5, atol=1e-5)
        src = scores_for(name, row.tag)
        idx = x["sel"]
        require(src["success"][idx].all() and np.array_equal(src["ids"][idx], x["ids"]), row)
        count += 1
    return count


if __name__ == "__main__":
    info = {}
    for n in MODELS:
        info[n] = dict(conditional_offset=check_offset(n), second_level=check_level(n),
                       repeats=check_repeat(n), controls=check_controls(n))
        print(n, info[n], flush=True)
    write(OUT / "auxiliary_checks.json", info)
