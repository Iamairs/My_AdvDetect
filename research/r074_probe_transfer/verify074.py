"""只读复核现有批次、分数与报告。不会训练、推理、更新阈值或重新生成页面。"""
from collections import Counter
from threadpoolctl import threadpool_limits

from base074 import HERE, TARGETS, check, digest, read
from metrics074 import ev, REPORT
from audit074 import (verify_metrics, verify_ci, verify_matched, verify_explanations,
                      verify_context, verify_post_reflection, verify_amplitudes)
from gpu074 import verify, RECORD
import report074 as page


def run():
    record=read(REPORT/"checks.json")
    for name,sha in record["code"].items():
        check(digest(HERE/name)==sha,("分析代码已变动",name))
    for name,sha in record["results"].items():
        check(digest(REPORT/name)==sha,("统计结果已变动",name))
    check(ev.complete()==record["evaluation"],"评价批次已变动")
    done=read(ev.DONE)
    check(done["gpu_stage"]==digest(RECORD) and done["gpu_new_observations"]==verify(),
          "设备批次记录已变动")
    for target in TARGETS:
        for tag in ev.POSTPONED:
            check(not ev.path(target,tag).exists() and
                  not (ev.DEST/"segments"/target/tag).exists(),"推迟项不应进入本批次")
    counts=Counter()
    for target in TARGETS:
        verify_metrics(target,counts)
    counts["interval_rows"]=verify_ci()
    verify_matched(counts)
    verify_explanations(counts)
    verify_context(counts)
    verify_post_reflection(counts)
    verify_amplitudes(counts)
    for name,n in counts.items():
        check(record["counts"][name]==n,("核对项数量变化",name))
    check(page.DEST.read_text(encoding="utf-8")==page.build(),"报告与统计结果不一致")
    print("通过只读复核",record["evaluation"],"报告",digest(page.DEST))


if __name__=="__main__":
    with threadpool_limits(2):
        run()
