"""Use the same verified addendum and population labels for both exports."""

import yaml
from settings import DEST, HERE, MODELS, read_json, sha, require
from catalog import MODEL_NAMES

PEAK = "relative_peak"
PEAK_LABEL = "深层五中心比值峰值"
METRICS = dict(
    all="八项平均",
    six="前六项",
    four="4/255 三项",
    eight="8/255 三项",
    l2="CW 和 DeepFool",
    normal="常规误报",
    external="新车误报",
    shift1="右移后正常误报",
    before_four="4/255 配对原位置",
    after_four="4/255 配对右移后",
    before_eight="8/255 配对原位置",
    after_eight="8/255 配对右移后",
)


def checked(label):
    source = read_json(DEST / (label + "_verification.json"))
    for key, digest in source["tables"].items():
        require(sha(DEST / (key + ".csv")) == digest, (key, "verify before export"))
    for key, digest in source.get("files", source.get("code", {})).items():
        require(sha(HERE / key) == digest, (key, "source changed"))
    return source


def panels():
    checked("operating")
    relative = checked("relative")
    chosen = list(relative["models"])
    require(0 < len(chosen) and set(chosen) <= set(MODELS), "verified model names")
    label = ["", "单模型", "两模型平均", "三模型平均", "四模型平均"][len(chosen)]
    return dict(
        models={"macro": label, **{name: MODEL_NAMES[name] for name in chosen}},
        population="、".join(MODEL_NAMES[name] for name in chosen),
        method=PEAK,
        display=PEAK_LABEL,
        metrics=METRICS,
        targets=yaml.safe_load((HERE / "operating_points.yaml").read_text("utf-8"))[
            "targets_percent"
        ],
    )
