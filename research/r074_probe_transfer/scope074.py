"""按用户新范围运行。复用原绑定的前向、分段和计数，不触及任何取整实验。"""
from contextlib import contextmanager

import yaml

from base074 import HERE, S, TARGETS, check, signatures, digest, read, write, stamp
import evaluate074 as full
from evaluate074 import DEST, LOCK, bind, inputs, normal, path, raw_group, verified
import run074 as engine

CONFIG=yaml.safe_load((HERE/"scope.yaml").read_text(encoding="utf-8"))
POSTPONED=set(CONFIG["postponed"])
DONE=DEST/CONFIG["completion"]
NOTICE=DEST/"current_scope.json"
original_groups=full.groups


def groups(target):
    order=original_groups(target)
    selected=[tag for tag in order if tag not in POSTPONED]
    c=CONFIG["per_target"]
    check(POSTPONED=={"q8__"+k for k in S["storage"]},"postponed conditions")
    check(len(selected)==sum(c.values())==len(set(selected)),"unexpected number of conditions")
    check(set(order)-set(selected)==POSTPONED and not any("q8" in tag for tag in selected),"storage")
    check(set(selected)==set(S["conditions"]+S["controls"])|{
        src+"__"+k for src in TARGETS[target]["sources"] for k in S["conditions"][:S["transfer_count"]]},
        "scope")
    return selected


def manifest():
    check(not CONFIG["automatic_resume"],"deferred groups must remain paused")
    check(digest(LOCK)==CONFIG["binding"],"original input lock")
    check(read(LOCK)["runtime"]==engine.runtime() and read(LOCK)["code"]==signatures("evaluate074.py"),
          "bound code")
    return dict(freeze=digest(LOCK),code=signatures("scope.yaml","scope074.py"),
                active={t:groups(t) for t in TARGETS},postponed=sorted(POSTPONED))


def require_unchanged():
    notice=read(NOTICE)
    check(all(notice[k]==v for k,v in manifest().items()),"changed execution scope")


@contextmanager
def active_only():
    # 旧引擎只通过 groups 枚举和 DONE 判断完成。限当前进程覆盖这两个入口。
    # 使用独立完成标识，保留原程序哈希与此前每一段的身份。
    previous=(full.groups,full.DONE)
    try:
        full.groups,full.DONE=groups,DONE
        yield
    finally:
        full.groups,full.DONE=previous


def complete():
    require_unchanged()
    check(read(DONE)["freeze"]==digest(LOCK),"unaligned evaluation")
    with active_only():
        key=full.complete()
    for target,stored in read(DONE)["groups"].items():
        check(set(stored)==set(groups(target)),"scope mismatch")
    return key


def run():
    meta=manifest()
    if not NOTICE.exists():
        for t in TARGETS:
            for tag in POSTPONED:
                check(not path(t,tag).with_suffix(".json").exists() and
                      not (DEST/"segments"/t/tag).exists(),"postponed operation already started")
        write(NOTICE,dict(**meta,at=stamp(),requested_at=CONFIG["requested_at"]))
    require_unchanged()
    print(stamp(),"current scope",len(groups("vgg19")),"per target, deferred",sorted(POSTPONED),flush=True)
    with active_only():
        engine.main()
    print(stamp(),"current scope verified",complete(),flush=True)


if __name__=="__main__":
    run()
