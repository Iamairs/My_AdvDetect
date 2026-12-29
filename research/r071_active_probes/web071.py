"""整理 r071 已核验的指标，生成不依赖服务端、网络字体或图表库的中文报告。"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import analyze071 as a
from report071 import NAMES, TAG

SRC = a.HERE / "web"
DEST = a.ROOT / "docs/studies/20261229_主动干预检测/检测报告.html"
SEED = a.SEEDS[0]
METHODS = a.MAIN + ["md", "jpeg", "jad", "regression", "gap"] + a.PEERS + a.EXTRA
CONTROLS = ["normal", "external", "noise_8", "gaussian4", "speckle", "brightness", "mistakes", "unseen_correct"]
SETS = {"direct": a.DIRECT, **a.TRANSFER, "q8": a.STORAGE}
KEYS = [t for group in SETS.values() for t in group]


def verify_files():
    lock = a.read(a.OUT / "frozen.json")
    audit = a.read(a.REPORT / "numeric_check.json")
    for name, expected in {**lock["code"], **audit["sign"]}.items():
        a.check(a.digest(a.HERE / name) == expected, name)
    for name, expected in audit["reports"].items():
        a.check(a.digest(a.REPORT / name) == expected, name)
    rec = a.read(a.REPORT / "recovery.json")
    a.check(rec["reference"] == a.digest(a.OUT / "frozen.json"), "frozen recovery")
    a.check(rec["output"] == a.digest(a.REPORT / "recovery.csv"), "recovery")
    a.check(set(METHODS) == set(a.ALL) == set(NAMES) and len(METHODS) == 32, "method list")
    return audit, rec


def table(name):
    return pd.read_csv(a.REPORT / (name + ".csv"), encoding="utf-8-sig")


def clean_md_example(panel):
    """Only re-read original ordinary images. Compare two choices of center, holding the features fixed."""
    import torch
    from base071 import INFO, source_data, setup
    from advdetect.models.mstar import MstarResNet18
    from score071 import original
    from stages071 import ensure_frozen

    setup(SEED)
    ensure_frozen(SEED, evaluation=True)
    weights = a.ROOT / INFO["checkpoint"].replace(chr(92), "/")
    a.check(a.digest(weights) == INFO["weight"], "ResNet18")
    model = (
        MstarResNet18(torch.load(weights, map_location="cpu", weights_only=True)).eval().requires_grad_(False)
    )
    normal = panel["normal"]
    stats = torch.load(a.OUT / str(SEED) / "stats.pt", map_location="cpu", weights_only=True)["md"]
    a.check(tuple(stats["centers"].shape) == (10, 512), "centers")
    clean = source_data().clean("normal")[normal["ids"]]
    signed, raw = [], []
    with torch.inference_mode():
        for chip in torch.from_numpy(clean).split(a.P["runtime"]["chunk"]):
            out = original(model, chip)
            signed.append(out["signed"])
            raw.append(out["raw"])
        f = (torch.cat(signed).double() - stats["mean"]) / stats["std"]
        diff = f[:, None] - stats["centers"][None]
        scores = ((diff @ stats["inv"]) * diff).sum(-1).numpy()
        predicted = torch.cat(raw).argmax(1).numpy()
    a.check(np.array_equal(normal["pred"], predicted), "ordinary predictions")
    np.testing.assert_allclose(
        scores[np.arange(len(scores)), predicted], normal["md"], rtol=1.0e-4, atol=1.0e-4
    )
    nearest = scores.argmin(1)
    disagreements = np.flatnonzero(nearest != predicted)
    pos = disagreements[np.argmin(normal["ids"][disagreements])]
    example = dict(
        n=len(scores),
        mismatches=len(disagreements),
        true=INFO["classes"][normal["label"][pos]],
        predicted=INFO["classes"][predicted[pos]],
        closest=INFO["classes"][nearest[pos]],
        predDistance=float(normal["md"][pos]),
        nearestDistance=float(scores[pos, nearest[pos]]),
    )
    a.check(
        (example["mismatches"], example["true"], example["predicted"], example["closest"])
        == (3, "2S1", "BTR60", "2S1"),
        "different MD example",
    )
    np.testing.assert_allclose(
        [example["predDistance"], example["nearestDistance"]], [125.0482, 88.1457], atol=0.0001
    )
    return example, INFO["classes"]


def block_example(chip, normal, i):
    """Replay one fixed central block with the original sampler. Export no pixels or image IDs."""
    import torch
    from base071 import DEV, R
    from fit071 import learned
    from probes071 import mask_proj, plans, polytope, proj_draws

    model = learned(SEED, "proj")
    # Keep the evaluation batch shape and draw table. No fitting or new detector scores.
    x = torch.from_numpy(chip).to(DEV).repeat(R["chunk"], 1, 1, 1)
    row = col = 32
    with torch.inference_mode():
        context, _, width, target, _ = polytope(x, mask_proj(DEV))
        probs = model(context).softmax(1)
        draws = plans(DEV)["proj"]
        views, loss = proj_draws(x, model, draws)
        rms = (views - x[:, None]).square().flatten(1).mean(1).sqrt()
        np.testing.assert_allclose(
            [loss[0].item(), rms[0].item()], [normal["proj_loss"][i], normal["proj_rms"][i]], rtol=2.0e-5
        )
        u = draws[0, row, col]
        cdf = probs.cumsum(1)[0, :, row, col].contiguous()
        bins = torch.searchsorted(cdf, u).clamp_max(len(cdf) - 1)
        steps = round(width[0, 0, row, col].item() * 255)
        original = round(target[0, 0, row, col].item() * steps)
        ix, iy = 2 * row, 2 * col
        movement = 255 * (views[0, :, 0, ix : ix + 2, iy : iy + 2] - x[0, 0, ix : ix + 2, iy : iy + 2])
        shifts = (bins.float() / (len(cdf) - 1) * steps).round().long() - original
        expected = shifts[:, None, None] * x.new_tensor([[1, -1], [-1, 1]])
        torch.testing.assert_close(movement, expected, rtol=0, atol=1e-4)
        prob = [round(float(p), 8) for p in probs[0, :, row, col].tolist()]
        random = [round(float(v), 8) for v in u.tolist()]
        a.check((steps, original, len(prob), len(random)) == (46, 25, 33, 8), "example block")
        a.check(np.array_equal(np.searchsorted(np.cumsum(prob), random), bins.tolist()), "rounded CDF")
        return dict(
            prob=prob,
            u=random,
            bins=bins.tolist(),
            shift=shifts.tolist(),
            width=steps,
            original=original,
            row=row,
            col=col,
        )


def score_example(panel, rec, classes):
    """First shared archived case in index order, never chosen for the score or alarm."""
    groups = ["normal", "pgd_4_255", "vgg19__pgd_4_255", "vit_tiny_patch16__pgd_4_255"]
    ids = sorted(set.intersection(*(set(panel[g]["ids"]) for g in groups)))
    from base071 import source_data

    chip = source_data().clean("normal")[ids[0] : ids[0] + 1]
    (pos,) = np.flatnonzero(panel["normal"]["ids"] == ids[0])
    block = block_example(chip, panel["normal"], pos)
    rows = []
    for tag in groups:
        pack = panel[tag]
        (index,) = np.flatnonzero(pack["ids"] == ids[0])
        file = a.OUT / "recovery_diagnostic" / (tag + ".npz")
        a.check(a.digest(file) == rec["files"][file.name], tag)
        with np.load(file, allow_pickle=False) as f:
            a.check(np.array_equal(f["ids"], pack["ids"]), tag)
            preds = f["predictions"][index]
        d, v = pack["proj_raw"][index], pack["proj_spread"][index]
        score = pack["proj"][index]
        eps = a.P["runtime"]["eps"]
        np.testing.assert_allclose(np.log(d + eps) - np.log(1.125 * v + eps), score, atol=3.0e-6)
        rows.append(
            dict(
                tag=tag,
                prediction=classes[pack["pred"][index]],
                truth=classes[pack["label"][index]],
                changes=int((preds != pack["pred"][index]).sum()),
                d=float(d),
                v=float(v),
                score=float(score),
                md=float(pack["md"][index]),
            )
        )
    a.check(len(ids) == 11 and all(r["changes"] == 0 for r in rows), "example")
    return dict(n=len(ids), rows=rows, block=block)


def inventory(panel):
    raw = table("detail")
    f = raw[raw.seed == SEED].set_index(["method", "group", "rule"]).sort_index()
    a.check(f.index.is_unique, "duplicated conditions")
    extra = table("全部来源逐项").set_index(["方法", "来源", "攻击条件"]).sort_index()
    labels = {"": "ResNet18", "vgg19": "VGG19", "vit_tiny_patch16": "ViT-Tiny", "q8": "ResNet18 取整后"}
    sizes = {name: int(f.loc[("proj", name, "fixed"), "n"]) for name in KEYS + CONTROLS}
    values = {}
    cutoffs = a.thresholds(SEED, panel["normal"])
    normal_n = sizes["normal"]
    rules = {"k": "fixed", "k1": "strict", "source": "source", "equal": "same_fp"}
    paired = {name: a.paired(panel[name], panel["normal"]) for name in KEYS}
    for key in METHODS:

        def line(name, rule="fixed"):
            return f.loc[(key, name, rule)]

        ordinary = panel["normal"][key]
        thresholds = {s: float(cutoffs[rule][key]) for s, rule in rules.items()}
        thresholds["empirical1"] = float(np.sort(ordinary)[-int(normal_n * a.E["secondary_fpr"]) - 1])
        controls = {name: {k: int(line(name, rule).k) for k, rule in rules.items()} for name in CONTROLS}
        controls["normal"]["empirical1"] = int((ordinary > thresholds["empirical1"]).sum())
        for group in CONTROLS[1:]:
            if group == "mistakes":
                q = panel["normal"]
                measurements = q[key][q["pred"] != q["label"]]
            elif group == "unseen_correct":
                q = panel["external"]
                measurements = q[key][q["pred"] == q["label"]]
            else:
                measurements = panel[group][key]
            a.check(len(measurements) == sizes[group], group)
            controls[group]["empirical1"] = int((measurements > thresholds["empirical1"]).sum())
        data = {}
        for name in KEYS:
            src, _, tag = name.rpartition("__")
            r = line(name)
            z = extra.loc[(NAMES[key], labels[src], TAG[tag])]
            pos = panel[name][key]
            clean = ordinary[paired[name]]
            auc = a.auc(pos, ordinary)
            n = len(pos)
            a.check(abs(auc - r.auroc) < 1.0e-10 and abs(z["AUROC(%)"] - auc * 100) < 0.000051, name)
            a.check(n == sizes[name] == r.n == z["成功误判数"], name)
            # Preserve integer counts and ties. Rounded percentages can change a macro average.
            minimum = float(np.sort(pos)[-((95 * n + 99) // 100)])
            fp95 = int((ordinary >= minimum).sum())
            counts = {s: int((pos > cut).sum()) for s, cut in thresholds.items()}
            for s, rule in rules.items():
                a.check(counts[s] == line(name, rule).k, (key, name, s))
                a.check(int((ordinary > thresholds[s]).sum()) == controls["normal"][s], (key, s))
            a.check(counts["k"] == z["5%目标下检出数"] and counts["k1"] == z["1%目标下检出数"], name)
            for actual, col in [
                (counts["equal"] / n, "经验TPR@5%FPR(%)"),
                (counts["empirical1"] / n, "经验TPR@1%FPR(%)"),
                (fp95 / normal_n, "经验FPR@95%TPR(%)"),
            ]:
                a.check(abs(actual * 100 - float(z[col])) < 0.000051, (name, col))
            # Same clean counterparts at each threshold, from already recorded scores.
            starts = {
                s: [int((clean > cut).sum()), int(((clean <= cut) & (pos > cut)).sum())]
                for s, cut in thresholds.items()
            }
            a.check(starts["k"] == [z["本组底图原有误报数"], z["底图未报但受扰后报警数"]], name)
            data[name] = dict(
                auc=round(100 * auc, 8),
                **counts,
                fp95=fp95,
                tp95=int((pos >= minimum).sum()),
                start=starts,
                cut95=minimum,
                scenes=int(z["父场景数"]),
            )
        values[key] = dict(name=NAMES[key], tests=data, controls=controls, cut=thresholds)
    return sizes, values


def extra_results():
    recovery = table("recovery")
    rows = {}
    for t, part in recovery.groupby("group", sort=False):
        lines = part.set_index("subset")
        rows[t] = {k: [int(line.k), int(line.n)] for k, line in lines.iterrows()}
        rows[t]["correct"] = int(lines.loc["all", "avg_correct"])
    stable = table("detail")
    stable = stable[(stable.rule == "fixed") & stable.group.isin(a.E["seeds_sensitivity"])]
    seeds = {}
    for key in a.MAIN + ["md"]:
        v = stable[stable.method == key].set_index(["seed", "group"])
        seeds[key] = {t: [int(v.loc[(s, t), "k"]) for s in a.SEEDS] for t in a.E["seeds_sensitivity"]}
    match = table("source_match")
    pairs = {}
    for key in METHODS:
        pairs[key] = {}
        for src in a.TRANSFER:
            tmp = match[(match.source == src) & (match.method == key)]
            a.check(set(tmp.group) == set(a.DIRECT[:6]) and len(tmp) == 6, (key, src))
            pairs[key][src] = {
                r.group: [int(r.n), int(r.target), int(r.transferred), int(r.only_direct), int(r.only_transfer)]
                for r in tmp.itertuples()
            }
    stored = table("storage")
    same = {
        m: {
            r.group: dict(
                retained=int(r.retained), n=int(r.n), raw=r.raw_retained * 100, quantized=r.rounded * 100
            )
            for r in stored[stored.method == m].itertuples()
        }
        for m in METHODS
    }
    return dict(recovery=rows, stability=seeds, pairs=pairs, storage=same)


def content():
    audit, rec = verify_files()
    panel = a.available(SEED, False)
    sizes, values = inventory(panel)
    md, classes = clean_md_example(panel)
    case = score_example(panel, rec, classes)
    data = dict(
        names=METHODS,
        sets=SETS,
        controls=CONTROLS,
        counts=sizes,
        methods=values,
        mdExample=md,
        sample=case,
        replicates=a.SEEDS,
        checks=[audit["checked_counts"], audit["checked_auc"]],
        **extra_results(),
    )
    # Check the prose against the independently audited tables. Never reuse on another run silently.
    b = table("summary")
    main = b[(b.seed == SEED) & (b.rule == "fixed")].set_index("method")
    for method, expected in {
        "proj": [97.86, 92.45, 5.08, 4.74, 99.22, 25.70, 11.18],
        "md": [98.16, 92.16, 4.24, 36.14, 98.25, 75.94, 72.23],
    }.items():
        seen = main.loc[
            method, ["auc_direct8", "direct8", "normal", "external", "direct6", "vgg19", "vit_tiny_patch16"]
        ].values.astype(float)
        np.testing.assert_allclose(100 * seen, expected, rtol=0, atol=0.00501)
    a.check(sum(sizes[t] for t in a.DIRECT) == 3374, "direct size")
    a.check(
        sum(sizes[t] for t in SETS["vgg19"]) == 851 and sum(sizes[t] for t in SETS["vit_tiny_patch16"]) == 455,
        "transfer size",
    )
    a.check(data["recovery"]["pgd_4_255"]["unchanged"] == [462, 462], "PGD control")
    np.testing.assert_allclose(
        [values["proj"]["cut"]["k"], values["proj"]["cut"]["k1"], values["md"]["cut"]["k"]],
        [1.210447, 1.673130, 92.6805],
        atol=0.00001,
    )
    for method in METHODS:
        tests = values[method]["tests"]
        for group in ("direct8", "direct6", "vgg19", "vit_tiny_patch16"):
            keys = a.GROUPS[group]
            avg = np.mean([tests[g]["k"] / sizes[g] for g in keys])
            auc = np.mean([tests[g]["auc"] for g in keys])
            a.check(abs(avg - main.loc[method, group]) < 1e-9, (method, group))
            a.check(abs(auc / 100 - main.loc[method, "auc_" + group]) < 1e-9, (method, group, "auc"))
    from legacy_metrics071 import extend

    extend(data, panel)
    a.check(len(data["names"]) == len(data["methods"]) == 38, "extended methods")
    # Keep the added prose tied to the same split and actual false-positive counts.
    for method, expected in {
        "csrd": [87.07, 48.63, 67.60, 57.12, 27, 153],
        "aspect": [87.88, 51.65, 74.64, 69.29, 16, 167],
        "aspect_soft": [81.81, 27.23, 72.86, 68.94, 33, 264],
        "csrd_512": [83.69, 35.77, 55.66, 42.91, 26, 113],
        "aspect_512": [83.66, 34.87, 62.80, 52.43, 30, 109],
        "aspect_soft_512": [78.37, 13.58, 54.87, 43.53, 18, 164],
    }.items():
        line = data["methods"][method]
        tpr = [
            100 * np.mean([line["tests"][t]["k"] / sizes[t] for t in a.GROUPS[g]])
            for g in ("direct8", "boundary", "vgg19", "vit_tiny_patch16")
        ]
        fp = [line["controls"][g]["k"] for g in ("normal", "external")]
        np.testing.assert_allclose(tpr + fp, expected, atol=0.00501, rtol=0)
        a.check(line["controls"]["normal"]["equal"] == 23, "matched ordinary errors")
    return data


def compile_html(data):
    page = (SRC / "report.html.in").read_text(encoding="utf-8")
    for key, val in (
        ("STYLE", (SRC / "report.css").read_text(encoding="utf-8")),
        ("SCRIPT", (SRC / "report.js").read_text(encoding="utf-8")),
        (
            "DATA",
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        ),
    ):
        marker = "<!--@" + key + "-->"
        a.check(page.count(marker) == 1, marker)
        page = page.replace(marker, val)
    a.check("<!--@" not in page and "fetch(" not in page, "not self contained")
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只验证已有网页能否按同一份结果重建")
    args = parser.parse_args()
    data = content()
    html = compile_html(data)
    if args.check:
        a.check(DEST.read_text(encoding="utf-8") == html, "web report mismatch")
    else:
        DEST.parent.mkdir(exist_ok=True, parents=True)
        draft = DEST.with_suffix(".html.part")
        draft.write_text(html, encoding="utf-8", newline="\n")
        draft.replace(DEST)
    print(DEST, len(html.encode("utf-8")), "bytes", len(data["methods"]), "scores", len(KEYS), "conditions")


if __name__ == "__main__":
    main()
