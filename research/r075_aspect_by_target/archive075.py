"""不改主结果。用已存的历史特征单独量化 MobileNetV1 成功样本变化的影响。"""

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

import base075 as b
import calibrate075 as cal
import evaluate075 as ev
import score075 as sc
import measure075 as m
from audit075 import roc
from base075 import f, s, read, check, write, digest

CFG = yaml.safe_load((b.HERE / "archive.yaml").read_text(encoding="utf-8"))
T = CFG["target"]
DEST = b.OUT / "archive_check"


def original(d):
    from common import PLAN, CACHE, CFG as archived

    info = PLAN["models"][T]
    ref = CACHE / (T + "_normal.npz")
    head = s.l.HEAD.parent / T
    check(archived["freeze_hash"] == CFG["source"] and info["data_hash"] == digest(ref), "normal archive")
    check(info["checkpoint"] == b.TARGETS[T]["sha"] and digest(head / "prepared.json") == CFG["head"], T)
    links = read(head / "prepared.json")
    check(
        links["head_sha256"] == digest(head / "head.pt")
        and links["normal_sha256"] == digest(head / "normal_state.npz"),
        "historical head",
    )
    state = torch.load(head / "head.pt", map_location="cpu", weights_only=True)
    train = b.read_fit(T, "train")
    rows = sorted(
        [r for r in d.manifest()["records"] if r["model_split"] == "train"], key=lambda r: r["output"]
    )
    with np.load(ref) as src:
        np.testing.assert_array_equal(src["train_hash"], [r["png_sha256"] for r in rows])
        np.testing.assert_array_equal(src["train_scene"], train["scene"])
        np.testing.assert_array_equal(src["train_angle"], train["az"])
        layers = [src[f"train{i}"] for i in range(3)]
    pca = [tuple(v[k].numpy() for k in ("mean", "basis", "std")) for v in state["pca"]]
    for v, group in zip(layers, pca, strict=True):
        np.testing.assert_allclose(v.astype(float).mean(0), group[0], atol=1e-12, rtol=0)
    with np.load(head / "normal_state.npz") as saved:
        expected = saved["scores"]
    return train, f.project(layers, pca), pca, expected


def rows(d, tag, normal, pca, token):
    file = d.PRIOR / "observations" / T / (tag + ".npz")
    obs = f.unpack(file, dict(model=T, role=tag, taps=b.TARGETS[T]["taps"], checkpoint=b.TARGETS[T]["sha"]))
    check(digest(file) == CFG["observations"][tag], tag)
    a = d.subset(T, tag)
    np.testing.assert_array_equal(obs["logits"].argmax(1), a["pred"])
    if tag == "normal":
        chosen = normal["ids"]
    else:
        _, _, _, chosen, _, _ = ev.candidate(d, T, tag, normal)
    ids = a["ids"][chosen]
    where = ev.positions(ids, normal["ids"])
    current = ev.get(T, tag, token)
    shared = np.isin(ids, current["ids"])
    np.testing.assert_array_equal(ids[shared], current["ids"])
    logits = obs["logits"][chosen]
    gap = logits.max(1) - logits[np.arange(len(ids)), a["label"][chosen]]
    summary = dict(
        archived=len(ids),
        shared=int(shared.sum()),
        max_logit_change=float(np.max(abs(logits[shared] - current["logits"]))),
        median_margin_kept=float(np.median(gap[shared])),
        median_margin_removed=float(np.median(gap[~shared])) if (~shared).any() else None,
    )
    v = f.project([obs[k][chosen] for k in ["early", "middle", "late"]], pca)
    return dict(x=v, pred=a["pred"][chosen], az=normal["az"][where], ids=ids, shared=shared), summary


def run(d):
    token = digest(ev.LOCK)
    check(cal.frozen() == read(ev.LOCK)["freeze"], "main freeze")
    primary = sc.get(T, "direct")
    train, x, pca, expected = original(d)
    data = {}
    summary = {}
    normal = ev.get(T, "normal", token)
    for tag in CFG["observations"]:
        data[tag], summary[tag] = rows(d, tag, normal, pca, token)
    z, pred, az = [np.concatenate([v[key] for v in data.values()]) for key in ("x", "pred", "az")]
    idx = cal.subsets(train["label"])
    scores = np.stack([cal.score(train, x, ids, z, pred, az) for ids in idx.values()])
    sizes = [len(v["ids"]) for v in data.values()]
    scores = dict(zip(data, np.split(scores, np.cumsum(sizes)[:-1], axis=2), strict=True))
    neg = scores.pop("normal")
    error = np.max(abs(neg[0, 0] - expected[normal["ids"]]))
    check(error < 1e-10, "archived normal score")
    reports = []
    for tag, obs in scores.items():
        for name, arr, control in [
            ("原设备全部", obs, neg),
            ("原设备交集", obs[:, :, data[tag]["shared"]], neg),
            ("本轮交集", primary[tag], primary["normal"]),
        ]:
            frame = pd.DataFrame(m.rows(T, tag, arr, control))
            independent = np.array(
                [
                    roc(q, r)
                    for scores1, scores0 in zip(arr, control, strict=True)
                    for q, r in zip(scores1, scores0, strict=True)
                ]
            )
            np.testing.assert_allclose(frame[["auc", "tpr"]].values, independent, rtol=0, atol=2e-10)
            group = m.publish(m.aggregate(frame))
            group.insert(0, "核对组", name)
            reports.append(group)
    table = pd.concat(reports, ignore_index=True)
    DEST.mkdir(exist_ok=True, parents=True)
    output = DEST / "MobileNetV1_存档成功样本复核.csv"
    output.write_bytes(m.csv_bytes(table))
    write(
        DEST / "verified.json",
        dict(
            main=token,
            inputs=CFG,
            results=summary,
            max_error=float(error),
            sha256=digest(output),
            code=b.signature("archive.yaml", "archive075.py", "audit075.py", "measure075.py"),
        ),
    )
    print(summary, "normal error", float(error))
    print(
        table.loc[
            (table["近邻规则"] == "K32") & table["总张数"].isin([2334, 512, 10]),
            ["核对组", "攻击方法", "总张数", "成功样本数", m.AUC, m.TPR],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    d = b.startup()
    with threadpool_limits(1, user_api="blas"):
        run(d)
