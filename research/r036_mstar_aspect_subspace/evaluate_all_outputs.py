import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_aspect import (
    CFG,
    CONDITIONS,
    OUT,
    ROLES,
    ROOT,
    legacy_scores,
    operating,
    score_all,
)
from summarize_aspect import LEGACY_EXTRA


def main():
    meta = json.loads((OUT / "角度元数据.json").read_text(encoding="utf-8"))
    rows = []
    with threadpool_limits(limits=2):
        for model in CFG["models"]:
            with np.load(OUT / f"{model}_features.npz") as f:
                features = dict(f)
            values, _, _ = score_all(
                model,
                features,
                np.arange(len(meta["train"])),
                meta,
                ROLES,
                successful_only=False,
            )
            prior = legacy_scores(model)
            at = ROOT / CFG["archive_baselines"] / f"{model}_scores.npz"
            with np.load(at) as saved:
                for role in ROLES:
                    prior[role].update(
                        {
                            short: saved[
                                f'{name}_{"clean" if role=="normal" else role}'
                            ]
                            for short, name in LEGACY_EXTRA.items()
                        }
                    )
            for role in ROLES:
                ix = np.arange(len(meta["test"]))
                values[role].update(
                    {method: (ix, scores) for method, scores in prior[role].items()}
                )
            for method, (_, clean) in values["normal"].items():
                for role in CONDITIONS:
                    scores = values[role][method][1]
                    assert len(scores) == len(clean)
                    metric = operating(clean, scores, clean)
                    rows.append(
                        dict(
                            model=model,
                            method=method,
                            condition=role,
                            count=len(scores),
                            auc=metric["auc"],
                            tpr_at_5=metric["tpr"],
                        )
                    )
    pd.DataFrame(rows).to_csv(
        OUT / "全部扰动输出逐模型逐攻击.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
