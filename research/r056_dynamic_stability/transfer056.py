"""Secondary cross-condition checks. No fitted parameters are used in the main tables."""

import numpy as np
import pandas as pd
from base056 import check, config, TAGS
from readout056 import (
    dataset,
    PROJECT,
    PAPER,
    NORMS,
    SOURCE,
    representation,
    scores,
    threshold,
    scan,
    auc,
    save,
    triplet,
)
from diagnose056 import representations

CFG = config("transfer056.yaml")
FIVE = PAPER["matched"]


def tasks():
    for protocol in CFG["train_excluding"]:
        if protocol == "one_condition":
            groups = [[s] for s in FIVE]
        elif protocol == "one_family":
            groups = list(CFG["families"].values())
        else:
            raise ValueError(protocol)
        for targets in groups:
            fit = [k for k in FIVE if k not in targets]
            check(
                not set(fit) & set(targets) and set(fit + targets) == set(FIVE), "transfer groups"
            )
            yield protocol, fit, targets
    yield "pooled", PROJECT["pooled"], FIVE
    yield SOURCE, [SOURCE], [tag for tag in FIVE if tag != SOURCE]
    if CFG["also_fit_all_project_conditions"]:
        yield "all_eight", TAGS, TAGS


def transfer(data):
    opts = CFG["fold_rotation"]
    alpha = CFG["fpr"]
    check(opts[0] == [PROJECT[k] for k in ("train", "calibrate", "test")], "base split")
    check(sorted(sum(CFG["families"].values(), [])) == sorted(FIVE), "families")
    rows = []
    n = data["normal"]
    for norm in [*NORMS["compare"], *CFG["controls"]]:
        if norm in CFG["controls"]:
            x = representations(data, norm)
        else:
            x = representation(data, norm=norm)
        for goal, fit_tags, targets in tasks():
            for k, (fit, cal, evaluate) in enumerate(opts):
                check({fit, cal, evaluate} == {0, 1, 2}, "rotate independently")
                train = n["fold"] == fit
                held = n["fold"] == evaluate
                z, _, m = scores(data, x, train, fit_tags, "full")
                cut = threshold(z["normal"][n["fold"] == cal], alpha)
                common = scan(z["normal"][held], alpha)
                normal = z["normal"][held]
                external = z["external"][data["external"]["fold"] == evaluate]
                noisy = z["noise_8"][held]
                for tag in targets:
                    a = data[tag]
                    group = triplet(data, z, tag, held)
                    base = a["ids"][a["fold"] == evaluate]
                    rows.append(
                        dict(
                            training=goal,
                            train_tags="|".join(fit_tags),
                            variant=norm,
                            tag=tag,
                            rotation=k,
                            fit=fit,
                            cal=cal,
                            held=evaluate,
                            train_triplets=m,
                            n=len(group.ids),
                            tp=(group.pos > cut).sum(),
                            tpr=np.mean(group.pos > cut),
                            auc=auc(group.pos, z["normal"][base]),
                            ordinary_n=len(normal),
                            common_tpr_at_fpr=np.mean(group.pos > common),
                            fp=(normal > cut).sum(),
                            fpr=np.mean(normal > cut),
                            external_n=len(external),
                            external_fp=(external > cut).sum(),
                            external=np.mean(external > cut),
                            noise8=np.mean(noisy > cut),
                        )
                    )
    return pd.DataFrame(rows)


def run():
    d = dataset("signed", TAGS, ["external"])
    frame = transfer(d)
    save("checks/holdout", frame)
    metrics = ["tpr", "common_tpr_at_fpr", "auc", "fpr", "external", "noise8"]
    s = frame.groupby(["training", "variant", "rotation"])[metrics].mean().reset_index()
    save("checks/rotations", s)
    print("primary split and per-training averages")
    print(s[s.rotation == 0].round(4).to_string(index=False))
    print("double norm, first split")
    print(
        frame[(frame.rotation == 0) & (frame.variant == NORMS["combined"])][
            ["training", "tag", "n", "tp", "tpr", "auc", "fp", "external_fp"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
