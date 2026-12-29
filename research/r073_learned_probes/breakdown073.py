"""固定主阈值下按真实车型、车辆序列号和父场景解释普通误报。"""

import numpy as np
import yaml
from threadpoolctl import threadpool_limits
from ops073 import HERE
from panels073 import old, locks, b, save, SEEDS, ORIG, panel

CFG = yaml.safe_load((HERE / "breakdown.yaml").read_text(encoding="utf-8"))


def count(obs, mask, alarm, base=None):
    true = obs["label"][mask]
    wrong = obs["pred"][mask] != true
    hits = alarm[mask]
    scenes, counts = np.unique(obs["scene"][mask][hits], return_counts=True)
    info = dict(
        n=len(true),
        alarms=int(hits.sum()),
        mistakes=int(wrong.sum()),
        hit_mistakes=int((hits & wrong).sum()),
        n_scenes=len(np.unique(obs["scene"][mask])),
        scenes_hit=len(scenes),
        peak_scene=int(counts.max(initial=0)),
    )
    if base is not None:
        info.update(new_alarm=int((hits & ~base[mask]).sum()), lost_alarm=int((~hits & base[mask]).sum()))
    return info


def main():
    fixed = locks()
    ref = old.available(ORIG, False)
    p, lm = panel(SEEDS[0], ref)
    limits = lm[CFG["rule"]]
    rows = []
    for tag in CFG["groups"]:
        v = p[tag]
        if tag != "external":
            for field in ("ids", "scene", "label"):
                np.testing.assert_array_equal(v[field], p["normal"][field])
        for key in CFG["methods"]:
            alarm = v[key] > limits[key]
            baseline = p["normal"][key] > limits[key] if tag != "external" else None

            def collect(subset, mask, name):
                rows.append(
                    dict(group=tag, method=key, subset=subset, name=name, **count(v, mask, alarm, baseline))
                )

            collect("all", np.ones(len(alarm), dtype=bool), "全部")
            for idx in np.unique(v["label"]):
                collect("class", v["label"] == idx, b.INFO["classes"][int(idx)])
            if tag == "external":
                for serial in np.unique(ref[tag]["serial"]):
                    collect("serial", ref[tag]["serial"] == serial, serial)
    x = save(rows, "false_alarms")
    keys = ["group", "method"]
    for col in ["n", "alarms", "mistakes", "hit_mistakes"]:
        a = x.query("subset=='all'").groupby(keys)[col].sum()
        for sub in ["class", "serial"]:
            s = x[x.subset == sub].groupby(keys)[col].sum()
            b.check(s.equals(a.loc[s.index]), "marginals")
    b.check(fixed == locks(), "immutable inputs")
    print(
        x[(x.method == "sensor_score_joint") & x.group.isin(["external", "normal", "noise_8"])].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
