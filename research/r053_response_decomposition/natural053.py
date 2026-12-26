"""Compare frozen scores on misclassified images, reusing scenes across all six conditions."""
import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from common053 import HERE, TAGS, table, require
from report053 import records, positions, retained, BASE
from hard053 import B, X, pair_values, conditioned, draw

SPEC = yaml.safe_load((HERE / "natural.yaml").read_text(encoding="utf-8"))


def resampled_rate(values, mask, pos, neg, weights):
    """The same scene can occur on both sides. Each eligible pair gets its two scene weights."""
    # Only keep columns corresponding to scenes with natural errors.
    keys, inv = np.unique(neg, return_inverse=True)
    group = pos[:, None] * len(keys) + inv
    width = weights.shape[1]

    def total(x):
        a = np.bincount(group.ravel(), weights=x.ravel(), minlength=width * len(keys))
        return np.einsum("ij,ij->i", weights @ a.reshape(width, len(keys)), weights[:, keys])

    count = total(mask)
    hits = total(values * mask)
    return np.divide(hits, count, out=np.full_like(hits, np.nan), where=count > 0)


def limits(values):
    valid = values[np.isfinite(values)]
    lo, hi = np.quantile(valid, B["bounds"]) if len(valid) else (np.nan, np.nan)
    return dict(draws=len(valid), lo=lo, hi=hi)


def compare(items):
    n = items["normal"]
    require(SPEC["tags"] == list(TAGS[:6]) and BASE in SPEC["methods"], "condition list")
    rows, macro = [], []
    for ref in SPEC["references"]:
        ctrl = items[ref]
        errors = np.flatnonzero(ctrl["pred"] != ctrl["label"])
        # Resample the union of observed scenes, not the list of individual errors.
        scenes = np.r_[n["scene"], ctrl["scene"]]
        index, weights = draw(scenes, B["seed"], B["draws"])
        neg = index[len(n["scene"]) + errors]
        by_method = {}
        for tag in SPEC["tags"]:
            a = items[tag]
            ix = positions(n["ids"], a["ids"])
            np.testing.assert_array_equal(n["scene"][ix], a["scene"])
            ok = retained(n, a, ix)
            pos = index[ix[ok]]
            masks = conditioned(a, ctrl, ok, errors)
            for k in SPEC["methods"]:
                wins = pair_values(a[k][ok], ctrl[k][errors])
                for rule in SPEC["matches"]:
                    mask = masks[rule]
                    eligible = mask.any(1)
                    pairs = mask.sum()
                    per_case = (wins * mask).sum(1)[eligible] / mask.sum(1)[eligible]
                    value = wins[mask].mean() if pairs else np.nan
                    balanced = per_case.mean() if pairs else np.nan
                    boot = resampled_rate(wins, mask, pos, neg, weights)
                    by_method.setdefault((k, rule), []).append((value, balanced, boot))
                    rows.append(dict(reference=ref, tag=tag, method=k, match=rule,
                                     n=ok.sum(), errors=len(errors), positives=eligible.sum(),
                                     negatives=mask.any(0).sum(), pairs=pairs, auc=value,
                                     equal_case=balanced, **limits(boot)))
        for (k, rule), values in by_method.items():
            raw, balanced, draws = zip(*values)
            # A draw with an empty condition is not an estimate of the six-condition mean.
            macro.append(dict(reference=ref, method=k, match=rule, conditions=len(values),
                              auc=np.mean(raw), equal_case=np.mean(balanced),
                              **limits(np.mean(draws, axis=0))))
    return rows, macro


def main():
    rows, macro = compare(records())
    table("errors/natural", rows)
    df = table("errors/natural_macro", macro)
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(X["threads"]):
        main()
