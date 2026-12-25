"""Cross-scene validation of chip-level normal amplitude conditioning."""
from threadpoolctl import threadpool_limits
from amplitude049 import fit, apply, prepare, KEYS
from base049 import (Q, OUT, data, config, load_result, TAGS, ROLES, save, evaluate, pilot_part,
                     sources, SETTINGS)
from uncertainty048 import bootstrap, ci, resample

C = config("amplitude_confirm.yaml")


def intervals(items, summary, keys, refs, name):
    protocol = SETTINGS["protocols"]["confirm"]
    w, groups = resample(items["normal"], protocol)
    records = []
    for alpha, metric in zip(Q["levels"], ("tpr", "tpr1")):
        dist = {k:bootstrap(items,k,protocol,w,groups,alpha)[0] for k in set([*keys,*refs])}
        for key in keys:
            for ref in [None, *refs]:
                if key == ref:
                    continue
                v = dist[key] if not ref else dist[key]-dist[ref]
                d = summary.loc[key,metric]-(summary.loc[ref,metric] if ref else 0)
                lo, hi = ci(v)
                records.append(dict(method=key, ref=ref or "absolute", metric=metric, point=d, lo=lo, hi=hi))
    save(name+"_intervals", records)


def run():
    normal = data.clean("normal")
    items = {t:dict(load_result(t), **prepare(t,normal)) for t in ROLES}
    model = fit(pilot_part(items["normal"]))
    keep = [k+"_"+c for c in C["curves"] for k in KEYS]+C["ablation"]
    for a in items.values():
        r = apply(a,model)
        a.update({k:r[k] for k in keep})
    name = "amplitude_confirm"
    summary = evaluate(items, [*KEYS,*keep], name)
    intervals(items,summary,C["primary"],C["refs"],name)
    data.write(OUT/(name+".json"), dict(source=sources("amplitude049.py", "amplitude_confirm.yaml",
                                                        "check_amplitude049.py"), tags=ROLES))


if __name__ == "__main__":
    with threadpool_limits(Q["threads"]):
        run()
