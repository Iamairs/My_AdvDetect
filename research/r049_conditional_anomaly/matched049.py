"""Ask how much preactivation distances tell us at similar logit gap or final feature distance."""
import numpy as np
from base049 import Q, P, TAGS, config, save, load_result, require

C = config("matched.yaml")


def mean(x):
    return np.mean(x) if len(x) else np.nan


def matched(a, clean, tag):
    # Reuse of controls is explicit. Give each matched positive a total weight of one.
    take = np.flatnonzero(a["success"] & (a["fold"] != Q["reference_fold"]))
    keep = np.flatnonzero(clean["fold"] != Q["reference_fold"])
    gap = abs(a["gap"][take,None]-clean["gap"][None,keep])
    ratio = np.sqrt(a["b_pos_pred"][take,None]/clean["b_pos_pred"][None,keep])
    ratio = np.maximum(ratio,1/ratio)
    ok = ((a["pred"][take,None] == clean["pred"][None,keep]) &
          (a["scene"][take,None] != clean["scene"][None,keep]))
    for mode in C["modes"]:
        mask = ok.copy()
        if mode in ("gap","both"):
            mask &= gap <= C["gap_max"]
        if mode in ("distance","both"):
            mask &= ratio <= C["distance_ratio"]
        idx,j = np.where(mask)
        i, c = take[idx], keep[j]
        require(np.all(a["ids"][i] != clean["ids"][c]),"image overlap")
        n = np.bincount(idx, minlength=len(take))
        for k in C["scores"]:
            win = (a[k][i]>clean[k][c]).astype(float)+.5*(a[k][i]==clean[k][c])
            total = np.bincount(idx, weights=win, minlength=len(take))
            score = total[n>0]/n[n>0]
            used, inverse, num = np.unique(c,return_inverse=True,return_counts=True)
            by_control = np.bincount(inverse, weights=win)/num if len(num) else []
            yield dict(tag=tag, method=k, condition=mode, positives=len(take),
                       matched=len(score), controls=len(used), comparisons=len(idx),
                       above=mean(score), equal_control=mean(by_control),
                       coverage=mean(n>0), gap_max=gap[idx,j].max(initial=0),
                       ratio_max=ratio[idx,j].max(initial=0))


if __name__ == "__main__":
    clean = load_result("normal")
    rows = [r for tag in TAGS for r in matched(load_result(tag),clean,tag)]
    tbl = save("matched",rows)
    print(tbl[tbl.method.isin(["b_raw_pred","a_pos_pred"])][
        ["tag","method","condition","positives","matched","controls","above","equal_control"]]
          .round(4).to_string(index=False))
