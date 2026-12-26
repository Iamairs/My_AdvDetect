"""Post-score top-two checks. True class and paired data are used for evaluation only."""
import numpy as np
from threadpoolctl import threadpool_limits

from common053 import R, TAGS, P, keep, table, csv, require
from rivals053 import joined


def counts(a,mask):
    top=a["pred"]
    second=a["runner"]
    y=a["label"]
    np.testing.assert_array_equal(top!=second,np.ones(len(top),bool))
    response=a["cost"].argmin(1)
    final=a["head_cost"].argmin(1)
    def n(condition):
        return (mask&condition).sum()
    return dict(n=mask.sum(),initial=n(top==y),runner_truth=n(second==y),
                minimum_truth=n(response==y),minimum_top=n(response==top),
                minimum_second=n(response==second),head_truth=n(final==y),head_top=n(final==top),
                beyond_top2=n((response!=top)&(response!=second)&(response==y)),
                wrong_despite_match=n((response==top)&(y!=top)),
                disagreement_on_correct=n((response!=top)&(y==top)))


def rows(items):
    summary=csv("conditional/screen").set_index("method")
    for t,a in items.items():
        use=keep(t,a)
        correct=a["label"]==a["pred"]
        prior=a["preference"]>summary.loc["preference","threshold"]
        for subset,mask in (("all",use),("right",use&correct),("wrong",use&~correct),
                            ("preference_alarm",use&prior),("missed",use&~prior)):
            if not mask.any():
                continue
            yield dict(tag=t,subset=subset,**counts(a,mask))


if __name__=="__main__":
    with threadpool_limits(R["cpu_threads"]):
        result=table("rivals/ranks",list(rows(joined("screen"))))
        v=result[result.subset=="all"]
        require(set(P["ordinary"]+TAGS)<=set(v.tag),"ranks")
        print(v.to_string(index=False))
