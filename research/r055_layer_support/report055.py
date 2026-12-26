"""Re-evaluate the fixed pair and all predeclared transfer pairs, using saved logits only."""

import numpy as np
import pandas as pd
from scipy.special import softmax

from source055 import OUT, MODEL, P, TAGS, require
from screen055 import threshold, metrics, auc
from path055 import controls, scale_on_normal, segment, center
from validate055 import read_result, V, TGT, ORD

KEY = V["primary"]
REPORT = OUT / "report"
REF = ["pid", "energy", "first", "fixed_product", "relative_margin", "label_only"]


def save(name, df):
    REPORT.mkdir(exist_ok=True, parents=True)
    df.to_csv(REPORT / (name + ".csv"), index=False, encoding="utf-8", float_format="%.12g")


def align(normal, a):
    ids = normal["ids"]
    require(np.all(ids[1:] > ids[:-1]), "normal IDs must be sorted and unique")
    j = np.searchsorted(ids, a["ids"])
    require(len(np.unique(j)) == len(j) and (j < len(ids)).all(), "invalid source IDs")
    for k in ("ids", "label", "scene", "fold"):
        require(np.array_equal(normal[k][j], a[k]), "misaligned " + k)
    return j


def load_validation(main):
    data = {t: read_result(main, t) for t in ("fit", "cal17", "cal", *TGT)}
    sources = ["fit", "cal17", "cal", "normal"]
    for i, t in enumerate(sources):
        for u in sources[:i]:
            require(not set(data[t]["scene"]) & set(data[u]["scene"]), "overlapping scenes")
    n = data["normal"]
    require(set(data["external"]["scene"]) <= set(n["scene"]), "external scene mismatch")
    for t, a in data.items():
        require(np.array_equal(a["pred"], a[main].argmax(1)), (main, t))
        if t in sources or t == "external":
            continue
        idx = align(n, a)
        if t in TAGS:
            valid = a["historical_success"] & (a["pred"] != a["label"])
            require(np.array_equal(valid, a["success"]), "wrong denominator")
            require(np.all(n["pred"][idx][valid] == a["label"][valid]), t)
            quant = data["q8_" + t]
            require(np.array_equal(a["ids"], quant["ids"]), "q8 row order")
            require(np.array_equal(quant["success"], quant["pred"] != a["label"]), t)
    return data


def readouts(left, right, factor):
    """PID metrics 2-4 retain the class correspondence defined by the primary network."""
    a, b = left.astype(float), right.astype(float)
    out = controls(a, b, factor)
    p, q = softmax(a, axis=1), softmax(b, axis=1)
    y = a.argmax(1)
    diff = p - q
    top = np.argsort(-a, kind="stable")[:, :3]
    gap = np.sort(a, axis=1)[:, -2:]
    u, v = center(a), factor * center(b)
    # Diagnostic controls added after screening. No score selection on the evaluation set.
    out.update(
        pid2=diff[np.arange(len(y)), y],
        pid3=np.take_along_axis(abs(diff), top, axis=1).sum(1),
        pid4=abs(diff).sum(1),
        prob_mse=(diff**2).mean(1),
        gap=gap[:, 0] - gap[:, 1],
        disagree=(y != b.argmax(1)).astype(float),
        amplitude=(u.std(1) - v.std(1)) ** 2,
        sorted_mse=((np.sort(u, axis=1) - np.sort(v, axis=1)) ** 2).mean(1),
        main_magnitude=(u**2).mean(1),
    )
    require(all(np.isfinite(s).all() for s in out.values()), "invalid readout")
    return out


def measure(data, main, aux):
    fit = data["fit"]
    factor = scale_on_normal(fit[main], fit[aux])
    raw = {t: readouts(r[main], r[aux], factor) for t, r in data.items() if t != "fit"}
    return raw, factor


def screening():
    from evaluate055 import load
    from images055 import unpack

    x = load(MODEL, "source", "fit")
    scale = scale_on_normal(x["z"], x["linear_z"])
    data = unpack({t: load(MODEL, "screen", t) for t in ("normal", "external", *TAGS)}, "screen")
    scores = {t: controls(a["z"], a["linear_z"], scale) for t, a in data.items()}
    df, s = metrics(scores, data)
    save("screen", df)
    save("screen_summary", s.reset_index())
    print("fold 0", (100 * s.loc[KEY, ["tpr", "tpr5", "normal", "external"]]).round(2).to_dict())


def proportion(x):
    return np.mean(x) if len(x) else np.nan


def diagnose(data, scores, main, aux, factor):
    """Log numerator and denominator, including shared errors and post-quantization subsets."""
    names = [KEY, *REF]
    q = {k: threshold(scores["cal"][k]) for k in names}
    decisions = {t: {k: v[k] > q[k] for k in names} for t, v in scores.items()}
    n = data["normal"]
    rows, paired, quantized, normal_groups = [], [], [], []
    for t in ("cal", "normal", *ORD, *TAGS):
        a = data[t]
        used = a["success"] if t in TAGS else np.ones(len(a["ids"]), bool)
        keep = decisions[t][KEY]
        pred, other = a["pred"], a[aux].argmax(1)
        right = other == a["label"]
        wrong = pred != a["label"]
        agreed = pred == other
        _, first, idx = segment(a[main], a[aux], factor)
        row = dict(
            tag=t,
            total=len(pred),
            n=used.sum(),
            detected=(keep & used).sum(),
            main_correct=(~wrong & used).sum(),
            aux_correct=(right & used).sum(),
            main_miss_accepted=(wrong & ~keep & used).sum(),
            aux_correct_detected=(right & keep & used).sum(),
            changed_rival=((first < 1) & (idx != other) & used).sum(),
            same_wrong=(agreed & wrong & used).sum(),
            same_wrong_detected=(agreed & wrong & used & keep).sum(),
            same_wrong_pid=(agreed & wrong & used & decisions[t]["pid"]).sum(),
            other_wrong=(~right & ~agreed & used).sum(),
            other_wrong_detected=(~right & ~agreed & used & keep).sum(),
        )
        rows.append(row)
        for k in REF:
            alt = decisions[t][k]
            paired.append(
                dict(
                    tag=t,
                    baseline=k,
                    n=used.sum(),
                    both=(keep & alt & used).sum(),
                    only_main=(keep & ~alt & used).sum(),
                    only_baseline=(~keep & alt & used).sum(),
                    neither=(~keep & ~alt & used).sum(),
                )
            )
        if t not in TAGS:
            groups = {
                "all": used,
                "correct": ~wrong,
                "wrong": wrong,
                "same": agreed,
                "different": ~agreed,
            }
            if t == "external":
                for key in ("serial", "label"):
                    for item in np.unique(a[key]):
                        groups[key + "_" + str(item)] = a[key] == item
            for name, ix in groups.items():
                normal_groups.append(
                    dict(
                        tag=t,
                        group=name,
                        n=ix.sum(),
                        wrong=(ix & wrong).sum(),
                        **{k: (ix & v).sum() for k, v in decisions[t].items()},
                    )
                )
            continue
        tag = "q8_" + t
        j = align(n, a)
        persist = used & data[tag]["success"]
        natural = n["pred"][j] != n["label"][j]
        for k in names:
            raw = scores[t][k][persist]
            quant = scores[tag][k][persist]
            neg = scores["normal"][k][j]
            quantized.append(
                dict(
                    method=k,
                    tag=t,
                    before=used.sum(),
                    n=persist.sum(),
                    raw_tp=(raw > q[k]).sum(),
                    q8_tp=(quant > q[k]).sum(),
                    raw_rate=proportion(raw > q[k]),
                    q8_rate=proportion(quant > q[k]),
                    raw_auc=auc(raw, neg),
                    q8_auc=auc(quant, neg),
                    negative_n=len(neg),
                    negative_wrong_n=natural.sum(),
                    raw_wrong_auc=auc(raw, neg[natural]),
                    q8_wrong_auc=auc(quant, neg[natural]),
                )
            )
    return dict(counts=rows, paired=paired, quantized=quantized, normals=normal_groups)


def report():
    screening()
    tables = {}
    for main, networks in V["pairs"].items():
        data = load_validation(main)
        for aux in networks:
            raw, ratio = measure(data, main, aux)

            def add(name, frame):
                tables.setdefault(name, []).append(frame.assign(main=main, aux=aux, scale=ratio))

            for alpha in V["alphas"]:
                df, summary = metrics(raw, data, alpha)
                add("methods", df.assign(alpha=alpha))
                add("summary", summary.reset_index().assign(alpha=alpha))
                if alpha == P["alpha"]:
                    print(
                        main,
                        aux,
                        (100 * summary.loc[KEY, ["tpr", "auc", "normal", "external"]])
                        .round(2)
                        .to_dict(),
                    )
            # A different calibration population, with all evaluation data held fixed.
            use17 = {**raw, "cal": raw["cal17"]}
            df, s = metrics(use17, data)
            add(
                "transfer17",
                s.reset_index().assign(cut=df.drop_duplicates("method")["cut"].to_numpy()),
            )
            for key, rows in diagnose(data, raw, main, aux, ratio).items():
                add(key, pd.DataFrame(rows))
    for name, frames in tables.items():
        save(name, pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    report()
