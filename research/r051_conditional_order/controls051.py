"""Benign changes, quantization, natural errors and strict low-margin comparisons."""
import numpy as np

from common051 import Q, TAGS, save_table, data, require, setup, select_images
from base048 import q8
from scores051 import read_scores, METHODS
from ablate051 import C, K
from evaluate051 import thresholds, mean, control_rows, matched
from diagnose051 import auc
from order051 import trained
from source051 import source_report
from utility051 import decomposition


def verify_controls(items):
    base = items["normal"]
    known = {r["target_serial"] for rows in data.records().values() for r in rows}
    unseen = {r["serial"] for r in data.external_records()}
    require(not known & unseen, "vehicle overlap")
    for tag in Q["controls"]:
        a = items[tag]
        require(not set(a["scene"]) & set(items["calibration"]["scene"]), tag+" scene leakage")
        if tag == "external":
            require(len(np.unique(a["scene"])) == len(a["scene"]), "external sampling")
        else:
            require(np.array_equal(a["ids"], base["ids"]), "control ids")
    for tag in C["quantized"]:
        a, q = items[tag], items["q8_"+tag]
        for field in ("ids", "scene", "label", "success"):
            require(np.array_equal(a[field], q[field]), tag+" quantization")


def paired_noise(items, methods):
    # An AUC against a benignly corrupted image is not a TPR at the calibrated clean threshold.
    for t in TAGS:
        a = items[t]
        pos = a["success"]
        for name in ["gaussian4", "speckle", "brightness"]:
            b = items[name]
            correct = b["pred"] == b["label"]
            common = pos & correct
            for key in methods:
                p, v = a[key][common], b[key][common]
                yield dict(tag=t, comparison=name, method=key,
                           success=pos.sum(), paired_n=common.sum(), n_correct=correct.sum(),
                           paired_win=mean((p > v).astype(float)+.5*(p == v)),
                           auc=auc(a[key][pos], b[key]), paired_auc=auc(p, v))


def quantized(items, methods):
    n = items["normal"]
    for tag in C["quantized"]:
        a, q = items[tag], items["q8_"+tag]
        ok = a["success"]
        survivors = ok & (q["pred"] != q["label"]) & (n["pred"] == n["label"])
        common = survivors & (a["pred"] != a["label"])
        for key in methods:
            t, t1 = thresholds(items["calibration"], key)
            v = a[key]
            w = q[key]
            yield dict(tag=tag, method=key, total=ok.sum(), survive=survivors.sum(), common=common.sum(),
                       fixed_before=mean(v[ok] > t), fixed_after=mean(w[ok] > t),
                       survives_before=mean(v[survivors] > t), survives_after=mean(w[survivors] > t),
                       common_before=mean(v[common] > t), common_after=mean(w[common] > t),
                       common_strict_before=mean(v[common] > t1), common_strict_after=mean(w[common] > t1),
                       common_auc=auc(w[common], n[key]), fixed_auc=auc(w[ok], n[key]))


def input_changes(items, normal):
    require(np.array_equal(q8(normal), normal), "8-bit clean inputs changed")
    for tag in C["quantized"]:
        x, ix = select_images(tag, normal)
        q, jx = select_images("q8_"+tag, normal)
        require(np.array_equal(ix, jx) and np.array_equal(q, q8(x)), "8-bit pairing")
        sel = items[tag]["success"]
        d = (q[sel].astype(float)-x[sel])*255
        a, b = items[tag], items["q8_"+tag]
        yield dict(tag=tag, n=int(sel.sum()), rms_255=np.sqrt((d*d).mean()),
                   max_255=abs(d).max(), changed_prediction=int((a["pred"][sel]!=b["pred"][sel]).sum()),
                   still_wrong=int((b["pred"][sel]!=b["label"][sel]).sum()))


def error_groups(items, methods):
    for group in ("normal", "calibration", "external"):
        a = items[group]
        names = data.manifest()["class_names"]
        for tag in names:
            i = names.index(tag)
            use = a["label"] == i
            wrong = use & (a["pred"] != a["label"])
            for key in methods:
                threshold = thresholds(items["calibration"], key)[0]
                alarm = a[key] > threshold
                yield dict(group=group, label=tag, method=key, n=use.sum(), errors=wrong.sum(),
                           false_alarms=alarm[use].sum(), alarms_on_errors=alarm[wrong].sum())


def report():
    setup()
    items = {tag:read_scores(tag, K) for tag in Q["priority"] + Q["controls"] +
             ["q8_"+tag for tag in C["quantized"]]}
    verify_controls(items)
    controls = save_table("benign", list(control_rows(items, METHODS)))
    save_table("by_class", list(error_groups(items, METHODS)))
    noise = save_table("noise_auc", list(paired_noise(items, METHODS)))
    quant = save_table("quantized", list(quantized(items, METHODS)))
    normal, model = data.clean("normal"), trained()
    variants = {t:decomposition(t, normal, model) for t in ("normal", "calibration", *Q["controls"])}
    weight_keys = ["raw_max", "weight_mean", "image_weighted", "normalized_local", "corrected_max"]
    save_table("weight_benign", list(control_rows(variants, weight_keys)))
    save_table("quantized_inputs", list(input_changes(items, normal)))
    save_table("source_labels_q8", [r for tag in C["quantized"] for r in
               source_report("q8_"+tag, normal, model)])
    wrong = items["normal"]["pred"] != items["normal"]["label"]
    wrong_ref = {k:v[wrong] for k, v in items["normal"].items()}
    save_table("matched_errors", [r for tag in TAGS for r in
               matched(items[tag], {"normal_wrong":wrong_ref}, tag, METHODS)])
    keys = ["corrected_max", "corrected_winner", "raw_max", "surprise", "black", "a_pos_pred", "b_raw_pred"]
    table = controls[(controls.split == "all") & (controls.method.isin(keys))]
    print(table.pivot(index="method", columns="tag", values="fpr").round(4).to_string())
    print(noise[(noise.comparison=="gaussian4") & noise.method.isin(keys)].pivot(
        index="method", columns="tag", values="auc").round(4).to_string())
    print(quant[quant.method.isin(["corrected_max", "corrected_winner", "raw_max", "a_pos_pred",
                                   "b_raw_pred"])].round(4).to_string(index=False))


if __name__ == "__main__":
    report()
