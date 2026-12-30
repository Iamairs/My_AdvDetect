"""从已核对的计数生成一份离线报告。HTML 不含图像、原始特征或模型。"""
import argparse
from pathlib import Path
import csv
import hashlib
import json
import math

import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=yaml.safe_load((HERE/"protocol.yaml").read_text(encoding="utf-8"))
OUT=ROOT/P["output"]
REPORT=OUT/"results"
DEST=ROOT/P["report"]/"检测报告.html"
TARGETS=list(P["targets"])
ATTACK=P["scoring"]["conditions"]
COLUMNS=["R","V","F","P","R2","V2","P2"]
NAMES=["score_state","md"]+[x+"_"+kind for x in COLUMNS for kind in ("response","joint","change","residual","independent")]
CONTROLS=["normal","external","noise_8","gaussian4","speckle","brightness"]
RULES=P["analysis"]["rules"]


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def records(name):
    with (REPORT/(name+".csv")).open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def read(name):
    return json.loads((REPORT/(name+".json")).read_text(encoding="utf-8"))


def val(s):
    if s is None or s=="":
        return None
    v=float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return round(v,9)


def fields(r,names):
    return [val(r[k]) for k in names]


def make_data():
    verify=read("checks")
    if verify["evaluation"]!=sha(OUT/"evaluation/complete_without_storage.json"):
        raise ValueError("evaluation changed")
    for k,v in verify["results"].items():
        if v!=sha(REPORT/k):
            raise ValueError(k)
    groups={t:["direct",*P["targets"][t]["sources"]] for t in TARGETS}
    scores={t:{} for t in TARGETS}
    for r in records("summary"):
        if r["scope"]!="confirm":
            continue
        t=r["target"]
        q=scores[t].setdefault(r["rule"],{})
        q[r["method"]]=dict(main=[fields(r,[k,k+"_auc",k+"_n",k+"_hit"]) for k in groups[t]],
             control=fields(r,CONTROLS),wrong=fields(r,["natural_wrong_n","natural_wrong_fp"]),
             neg=fields(r,["normal_n","normal_fp"]),cells={},fp={},pairs={},
             noisy=fields(r,[k+"_uniform_auc" for k in groups[t]]))
    for r in records("detail"):
        if r["scope"]!="confirm":
            continue
        z=scores[r["target"]][r["rule"]][r["method"]]
        z["cells"][r["tag"]]=fields(r,["n","hit","auc","matched_auc","vs_natural_error","new_hit","base_fp","vs_uniform"])
    for r in records("controls"):
        if r["scope"]!="confirm":
            continue
        z=scores[r["target"]][r["rule"]][r["method"]]
        if r["subset"]=="all":
            z["fp"][r["group"]]=fields(r,["n","alarm"])
        if r["subset"]=="correct_both":
            z["pairs"][r["group"]]=fields(r,["n","before","alarm","emerged","cleared"])
    bounds={t:{} for t in TARGETS}
    for r in records("paired_intervals"):
        if r["target"] not in TARGETS:
            continue
        own,alt=("V","R") if r["target"]=="vgg19" else ("R","V")
        if not any(r["method"]==own+"_"+m and r["reference"]==alt+"_"+m for m in ("response","joint","change")):
            continue
        bounds[r["target"]].setdefault(r["rule"],{}).setdefault(r["method"],{})[r["group"]]=fields(
            r,["point","lower","upper","draws"])
    best={t:{} for t in TARGETS}
    for r in records("paired_intervals"):
        t=r["target"]
        if t not in TARGETS or r["rule"]!="same_fp" or r["group"]!="direct":
            continue
        if r["reference"]=="best_simple":
            best[t][r["method"]]=fields(r,["point","lower","upper"])
    # 两项补充解释，固定为主种子、同误报，不参与任何选择。
    by_reader=[]
    for r in records("matched_targets"):
        if r["rule"]=="same_fp" and r["method"] in ["V_joint","R_joint","P_joint","score_state","md"]:
            by_reader.append([r["source"],r["method"],*fields(r,[
                "vgg19","resnet18","v_minus_r","lower","upper","draws"])])
    assert len(by_reader)==15
    pixel_gain={t:{} for t in TARGETS}
    for r in records("paired_intervals"):
        t=r["target"]
        if (t in TARGETS and r["rule"]=="same_fp" and r["group"] in groups[t]+CONTROLS[1:] and
                r["method"]=="P_joint" and r["reference"] in ("md","score_state")):
            pixel_gain[t].setdefault(r["group"],{})[r["reference"]]=fields(r,["point","lower","upper"])
    for t in TARGETS:
        assert set(pixel_gain[t])==set(groups[t]+CONTROLS[1:]) and all(len(v)==2 for v in pixel_gain[t].values())
    matched=[]
    for r in records("matched_sources"):
        if r["target"] not in TARGETS or r["rule"]!="fixed":
            continue
        matched.append([r["source"],r["target"],r["kind"],*fields(r,[
           "own","swapped","difference","lower","upper","occurrences","unique_base_ids","min_condition"])])
    limits={t:[] for t in TARGETS}
    for r in records("boundary"):
        if r["kind"]=="joint" and r["rule"]=="same_fp":
            limits[r["target"]].append([r["tag"],*fields(r,["main","kept","excluded","low","high"])])
    geometry={r["kind"]+"_"+r["pair"]:fields(r,["median","cross_both_more_different","n"])
              for r in records("normal_geometry")}
    pair_rows={t:{} for t in TARGETS}
    for r in records("pair_alarms"):
        if (r["scope"]!="confirm" or r["rule"]!="fixed" or r["kind"]!="joint"
                or int(r["seed"])!=P["training"]["seeds"][0] or r["tag"] not in ATTACK
                or r["subset"] not in ("all","unrepaired_both")):
            continue
        pair_rows[r["target"]].setdefault(r["tag"],{})[r["subset"]]=fields(r,[
             "n","own_only","swapped_only","both","neither"])
    after={t:{} for t in TARGETS}
    for r in records("after_reflection"):
        bucket=after[r["target"]].setdefault(r["rule"],{}).setdefault(r["tag"],{})
        bucket[r["probe"]]=[int(r[k]) for k in ("n","hit","still_wrong","still_hit","unchanged","unchanged_hit")]
    for t in TARGETS:
        assert all(len(after[t][k])==20 for k in ["fixed","same_fp"])
    sources={t:{} for t in TARGETS}
    for r in records("input_counts"):
        sources[r["target"]][r["tag"]]=fields(r,[
            "original_success","eligible","target_success","scenes"])
    vehicles={t:{} for t in TARGETS}
    for r in records("vehicle_counts"):
        col=r["group"]+"_"+r["class_name"]+"_"+r["serial"]
        tab=vehicles[r["target"]].setdefault(col,{})
        tab[r["method"]]=fields(r,["n","wrong","alarm","correct_alarm","wrong_alarm"])
    factors={t:{} for t in TARGETS}
    for r in records("response_factors"):
        if r["tag"] not in ATTACK or r["probe"] not in ("V","R"):
            continue
        factors[r["target"]].setdefault(r["tag"],{})[r["probe"]]=fields(r,[
            "n","raw_geometric_ratio","length2_geometric_ratio","weight_geometric_ratio",
            "change_geometric_ratio","centre_geometric_ratio","raw_larger","change_larger"])
    motion={t:{} for t in TARGETS}
    for r in records("motion"):
        if r["scope"]=="confirm" and r["tag"]=="normal":
            motion[r["target"]][r["probe"]]=fields(r,["move_median","med_response","flips","n"])
    amplitude={t:{} for t in TARGETS}
    for r in records("amplitude"):
        if r["group"]!="pair" or r["probe"]==("V" if r["target"]=="vgg19" else "R"):
            continue
        amplitude[r["target"]].setdefault(r["seed"],{})[r["fraction"]]=fields(
            r,["move","median_ratio","lower","upper","larger","n"])
    for t in TARGETS:
        assert set(scores[t])==set(RULES) and len(amplitude[t])==2
        assert all(len(a)==3 for a in amplitude[t].values())
        assert len(matched)==12 and len(geometry)==12 and len(best[t])==6
        assert len(pair_rows[t])==8 and len(factors[t])==8
        assert len(sources[t])==20 and len(vehicles[t])==16
        for op in scores[t].values():
            assert set(op)==set(NAMES)
            for record in op.values():
                assert len(record["cells"])==20 and len(record["fp"])==6 and len(record["pairs"])==4
    return dict(scores=scores,bounds=bounds,motion=motion,amplitude=amplitude,groups=groups,
                controls=CONTROLS,tags=ATTACK,seeds=P["training"]["seeds"],draws=P["analysis"]["draws"],
                evaluated=verify["evaluation"][:12],audit=verify["counts"],best=best,
                matched=matched,readers=by_reader,pixel_gain=pixel_gain,geometry=geometry,
                pairs=pair_rows,after=after,factors=factors,limits=limits,sources=sources,vehicles=vehicles)


def build():
    content=make_data()
    raw=json.dumps(content,separators=(",",":"),ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    template=(HERE/"report.html.in").read_text(encoding="utf-8")
    assert template.count("@@RESULTS@@")==1
    return template.replace("@@RESULTS@@",raw)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    body=build()
    if args.check:
        if DEST.read_text(encoding="utf-8")!=body:
            raise ValueError("旧页面与记录不一致")
    else:
        DEST.parent.mkdir(exist_ok=True,parents=True)
        DEST.write_text(body,encoding="utf-8",newline="\n")
    print(DEST,sha(DEST))
