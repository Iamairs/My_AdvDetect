"""Recalibrate with small subsets of normal scenes, keeping the entire evaluation fold fixed."""

import numpy as np
import pandas as pd
import yaml
from source055 import TAGS, P, HERE, require
from report055 import KEY, load_validation, measure, V, save

C = yaml.safe_load((HERE / "calibration.yaml").read_text(encoding="utf-8"))


def run():
    main, aux = V["main_pair"]
    data = load_validation(main)
    scores, _ = measure(data, main, aux)
    scene = data["cal"]["scene"]
    groups = np.unique(scene)
    require(max(C["scene_counts"]) <= len(groups) and C["per_scene"] == 1, "subset")
    rng = np.random.default_rng(C["seed"])
    repeats = C["repeats"]
    # One independent row per scene in each repetition, then sample scenes without replacement.
    sample = np.column_stack([rng.choice(np.flatnonzero(scene == g), size=repeats) for g in groups])
    selected = rng.permuted(sample, axis=1)
    result = []
    for n in C["scene_counts"]:
        col = int(np.ceil((n + 1) * (1 - P["alpha"]))) - 1
        cuts = np.sort(scores["cal"][KEY][selected[:, :n]], axis=1)[:, col]

        def rate(t):
            v = scores[t][KEY]
            if t in TAGS:
                v = v[data[t]["success"]]
            return 1 - np.searchsorted(np.sort(v), cuts, side="right") / len(v)

        tpr = np.mean([rate(t) for t in TAGS], axis=0)
        for name, values in [
            ("tpr", tpr),
            ("normal", rate("normal")),
            ("external", rate("external")),
        ]:
            for p in C["percentiles"]:
                result.append(
                    dict(
                        scenes=n,
                        repeats=repeats,
                        metric=name,
                        quantile=p,
                        rate=np.quantile(values, p),
                    )
                )
    df = pd.DataFrame(result)
    save("calibration_size", df)
    print(
        (100 * df.pivot(index="scenes", columns=["metric", "quantile"], values="rate"))
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    run()
