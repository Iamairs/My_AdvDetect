"""Compare correction, rejection and the intersection of both on identical inputs."""

import argparse
import numpy as np
import pandas as pd
import torch
import yaml

from study import (OUT, HERE, DEV, P, MODELS, TAGS, Pace, clean, classifier, digest, read, read_pack,
                   require, signatures, store_pack)
from metrics046 import table, mean, score, thresholds, cutoff
from capture import S, scores_for, inputs, current
from sensitivity import get
from denoise import load_denoiser, model_path

SPEC = yaml.safe_load((HERE / "purification.yaml").read_text("utf-8"))
DEPLOY = SPEC["score"]
ORIGINAL = 8


def data(name, tag, level):
    if level == ORIGINAL:
        return scores_for(name, tag)
    return read_pack(*get(name, tag))


def plurality(pred):
    # Among tied labels pick the one occurring first, never inspect labels or logits.
    counts = (pred[:, :, None] == pred[:, None, :]).sum(axis=-1)
    return pred[np.arange(len(pred)), counts.argmax(1)]


def direct_path(name, tag, level):
    return OUT / "direct" / str(level) / name / (tag + ".npz")


@torch.no_grad()
def direct():
    torch.set_num_threads(2)
    normal = clean("normal")
    den = {s: load_denoiser(s) for s in SPEC["direct_levels"]}
    pace = Pace()
    for name in MODELS:
        net = classifier(name)
        for tag in SPEC["roles"]:
            x, ctx = inputs(name, tag, normal)
            for level, model in den.items():
                path = direct_path(name, tag, level)
                ident = dict(name=name, tag=tag, level=level,
                             model=digest(model_path(level)), input_hash=digest(
                             OUT / "scores" / name / (tag+".npz")),
                             source=signatures("purification.py", "purification.yaml"))
                if current(path, ident):
                    continue
                predictions = []
                for a in torch.from_numpy(x).split(P["batch"]):
                    pace()
                    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                        d = model(a.to(DEV))
                    predictions.append(net(d).argmax(1).cpu().numpy())
                store_pack(path, dict(pred=np.concatenate(predictions), ids=ctx["ids"]), ident)
                print("direct", name, tag, level, flush=True)
            del x
        del net


def individual(x, line, m, target, use_direct=None):
    y = x["label"]
    raw_ok = x["pred"] == y
    votes = x["den_pred"]
    majority = plurality(votes)
    corrected = majority == y
    correct_by_draw = votes == y[:, None]
    flag = score(x, DEPLOY) > line[x["fold"]]
    require(np.array_equal(votes == x["pred"][:, None], x["same_top"]), "class consistency")
    stable = x["same_top"].all(1)
    same_pair = x["same_pair"].all(1)
    none_ok = ~correct_by_draw.any(1)
    # For each acceptance policy, decompose the same denominator into three disjoint outcomes.
    rec = dict(
        **target, n=int(m.sum()), raw_correct=raw_ok[m].sum(), raw_accuracy=mean(raw_ok[m]),
        one_correct=correct_by_draw[m,0].sum(), one_accuracy=mean(correct_by_draw[m,0]),
        random_accuracy=mean(correct_by_draw[m]), all_correct=correct_by_draw[m].all(1).sum(),
        vote_correct=corrected[m].sum(), vote_accuracy=mean(corrected[m]),
        lost_correct=(m & raw_ok & ~corrected).sum(), rescued=(m & ~raw_ok & corrected).sum(),
        all_wrong=(m & none_ok).sum(), all_wrong_detected=(m & flag & none_ok).sum(),
        all_wrong_rate=mean(flag[m & none_ok]), same_label=(m & stable).sum(),
        same_label_detected=(m & stable & flag).sum(), same_label_rate=mean(flag[m & stable]),
        same_pair_label=(m & stable & same_pair).sum(),
        same_pair_label_detected=(m & stable & same_pair & flag).sum(),
        voted_wrong=(m & ~corrected).sum(), voted_wrong_detected=(m & ~corrected & flag).sum(),
        detected_vote_wrong_rate=mean(flag[m & ~corrected]),
        any_vote_change=mean(~stable[m]), vote_change=mean((majority != x["pred"])[m]),
        alarms=flag[m].sum(), alarm_rate=mean(flag[m]),
        detected_correctable=(m & flag & corrected).sum(), missed_correctable=(m & ~flag & corrected).sum(),
        raw_accept_right=(m & ~flag & raw_ok).sum(), raw_accept_wrong=(m & ~flag & ~raw_ok).sum(),
        vote_accept_right=(m & ~flag & corrected).sum(), vote_accept_wrong=(m & ~flag & ~corrected).sum(),
        raw_accepted_wrong_rate=mean((~flag & ~raw_ok)[m]),
        vote_accepted_wrong_rate=mean((~flag & ~corrected)[m]),
        switch_correct=(np.where(flag, corrected, raw_ok) & m).sum(),
        switch_accuracy=mean(np.where(flag, corrected, raw_ok)[m]),
        change_when_clean_correct=mean((~corrected)[m & raw_ok]))
    if use_direct is not None:
        clean = use_direct == y
        rec.update(direct_correct=clean[m].sum(), direct_accuracy=mean(clean[m]),
                   direct_wrong=(m & ~clean).sum(), direct_wrong_detected=(m & ~clean & flag).sum(),
                   direct_accept_wrong=(m & ~clean & ~flag).sum(),
                   direct_accepted_wrong_rate=mean((~flag & ~clean)[m]))
    for method in ("raw", "vote"):
        require(rec[method+"_accept_right"] + rec[method+"_accept_wrong"] + rec["alarms"] == rec["n"],
                "policy outcomes")
    require(rec["voted_wrong"] + rec["vote_correct"] == rec["n"], "vote outcomes")
    require(rec["detected_correctable"] + rec["voted_wrong_detected"] == rec["alarms"], "alerts")
    return rec


def summarize(levels, include_direct):
    records, change = [], []
    for level in levels:
        for name in MODELS:
            a = data(name, "normal", level)
            line = thresholds(a, DEPLOY)
            # A cheap label-flip detector: no partial tie breaking at the same calibration budget.
            flips = (~a["same_top"]).sum(1)
            cuts = np.asarray([cutoff(flips[a["fold"] == k]) for k in [1,2,0]])
            for tag in SPEC["roles"]:
                x = data(name, tag, level)
                masks = {"all": np.ones(len(x["ids"]),bool)}
                if tag in TAGS:
                    masks["success"] = x["success"]
                    masks["clean_correct"] = a["pred"][x["ids"]] == x["label"]
                pred = None
                if include_direct:
                    q = read_pack(direct_path(name, tag, level))
                    require(np.array_equal(q["ids"], x["ids"]), "direct order")
                    pred = q["pred"]
                for group, mask in masks.items():
                    target = dict(model=name, level=level, tag=tag, group=group)
                    row = individual(x, line, mask, target, pred)
                    records.append(row)
                    z = (~x["same_top"]).sum(1)
                    hit = z > cuts[x["fold"]]
                    change.append(dict(**target, n=mask.sum(), alarms=hit[mask].sum(),
                                       fpr_or_tpr=mean(hit[mask]), thresholds=",".join(map(str,cuts))))
    dest = OUT if include_direct else OUT / "interim"
    dest.mkdir(parents=True, exist_ok=True)
    full = table("purification", records, dest)
    table("label_change", change, dest)
    counts = ["n", "all_wrong", "all_wrong_detected", "same_label", "same_label_detected",
              "same_pair_label", "same_pair_label_detected", "voted_wrong", "voted_wrong_detected",
              "alarms", "vote_accept_wrong", "vote_accept_right", "raw_accept_wrong",
              "raw_accept_right", "vote_correct", "raw_correct", "switch_correct", "lost_correct",
              "rescued", "detected_correctable", "missed_correctable"]
    rates = ["raw_accuracy", "random_accuracy", "vote_accuracy", "switch_accuracy", "alarm_rate",
             "any_vote_change", "vote_change", "vote_accepted_wrong_rate", "raw_accepted_wrong_rate"]
    if include_direct:
        counts += ["direct_correct","direct_wrong", "direct_wrong_detected", "direct_accept_wrong"]
        rates += ["direct_accuracy","direct_accepted_wrong_rate"]
    summary = []
    for (level, group), q in full.groupby(["level", "group"]):
        families = {k: [k] for k in q.tag.unique()}
        families.update(six=TAGS[:6], l2=TAGS[6:], eight=TAGS)
        for tag, roles in families.items():
            part = q[q.tag.isin(roles)]
            require(len(part)==len(MODELS)*len(roles), "incomplete treatment")
            merged = dict(level=level, group=group, tag=tag, **part[rates].mean().to_dict(),
                          **part[counts].sum().astype(int).to_dict())
            for key in ["all_wrong", "same_label", "same_pair_label", "voted_wrong"]:
                merged[key+"_rate_pooled"] = merged[key+"_detected"]/merged[key] if merged[key] else np.nan
            summary.append(merged)
    compact = table("purification_summary", summary, dest)
    show = compact[(compact.group == "success") & (compact.tag.isin(["eight","six","l2","cw","deepfool"])) |
                   (compact.tag.isin(["normal","external"]))]
    print(show[["level","tag","group",*rates, "all_wrong", "all_wrong_detected"]].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["vote", "direct", "summarize"])
    parser.add_argument("--levels", type=int, nargs="+", choices=SPEC["levels"], default=SPEC["levels"])
    args = parser.parse_args()
    if args.action == "direct":
        direct()
    else:
        summarize(args.levels, args.action == "summarize")
