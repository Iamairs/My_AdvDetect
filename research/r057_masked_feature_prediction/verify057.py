"""Independent reconstruction of scores, groups and low-FPR counts from saved observations."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from base057 import OUT, HEAD, S, T, TAGS, RUN, DEV, digest, read, write, reference, check, source, checked_model
from report057 import REPORT
from score057 import load, path, GROUPS, METHODS, SPATIAL
from train057 import load_fit
from cache057 import cached
from blocks057 import full_pass


def manual(positive, negative):
    x = np.r_[positive,negative]
    n = len(positive)
    return (rankdata(x)[:n].sum() - n*(n+1)/2)/(n*len(negative))


def derive(a, ref, tag, reg):
    ids = np.flatnonzero(ref["fold"] == S["test"]) if tag!="normal" else np.arange(len(ref["fold"]))
    for key in ["ids","label","scene","fold","success","pred","initial"]:
        np.testing.assert_array_equal(a[key],ref[key][ids])
    result = {}
    z = a["initial"].astype(float)
    check(np.array_equal(z.argmax(1), a["pred"]), "archived predictions")
    ranks = np.argsort(z,axis=1)
    i = np.arange(len(z))
    result["margin"] = z[i,ranks[:,-2]] - z[i,ranks[:,-1]]
    winner = a["grad_counts"].argmax(1)
    check(np.array_equal(a["tile"],winner), "tile")
    for name in SPATIAL:
        if name.endswith("error"):
            raw = a["tiles_"+name].astype(float)
        else:
            raw = np.stack([np.linalg.norm(a["z_"+name][:,j]-z, axis=1)**2/z.shape[1]
                            for j in range(a["z_"+name].shape[1])],axis=1)
            result["changes_"+name] = (a["z_"+name].argmax(2) != z.argmax(1)[:,None]).sum(1)
        result[name] = np.sum(raw,axis=1)/raw.shape[1]
        result["signed_"+name] = raw[i,winner]
    scaler, head = reg
    residual = head.predict(scaler.transform(a["mid"])) - a["deep"]
    result["ridge"] = (residual**2).mean(1)
    dss = np.column_stack([ref["features"][ids,j,domain,kind,k] for k in (1,0)
                           for j in range(10) for domain in (0,1) for kind in (0,1)])
    cfg = HEAD["parameters"]
    result["dss"] = (((dss - cfg["mean"]) / cfg["scale"]) * cfg["coefficient"]).sum(1) + cfg["intercept"]
    for k in METHODS:
        np.testing.assert_allclose(result[k], a[k], atol=1e-8, rtol=1e-6, err_msg=k)
    return result


def main():
    load_fit()
    for name in ["audit","change_audit"]:
        a = read(REPORT/(name+".json"))
        for f, v in a["reports"].items():
            check(digest(REPORT/f)==v,f)
    check(digest(REPORT/"intervals.csv")==read(REPORT/"resample.json")["intervals"], "intervals")
    n = load("normal")
    fit = n["fold"] == S["fit"]
    cal = n["fold"] == S["calibration"]
    test = n["fold"] == S["test"]
    w = n["label"] != n["pred"]
    old = OUT/"learning/fit"
    fit_arrays = cached("fit")
    np.testing.assert_array_equal(fit_arrays["ids"], n["ids"][fit])
    tail_n = int(fit.sum() % RUN["original_batch"])
    end = int(fit.sum()) - tail_n
    differences = {}
    for k, field in [("mid","mid"),("deep","deep"),("logits","initial")]:
        a = fit_arrays[k]
        b = n[field][fit]
        np.testing.assert_array_equal(a[:end], b[:end])
        differences[k] = float(np.max(np.abs(a-b)))
    if tail_n:
        images = source().clean("normal")[fit_arrays["ids"][end:]]
        with torch.no_grad():
            h, z, mid, deep = full_pass(checked_model(), torch.from_numpy(images).to(DEV))
        for k, data in [("mid",mid),("deep",deep),("logits",z),("complete",h.flatten(2).transpose(1,2))]:
            np.testing.assert_array_equal(fit_arrays[k][end:], data.cpu().numpy())
        np.testing.assert_array_equal(z.argmax(1).cpu().numpy(),n["pred"][fit][end:])
        print("fit tail matched",tail_n,"max difference vs full batches",differences,flush=True)
    scaler = StandardScaler().fit(np.load(old/"mid.npy"))
    head = Ridge(alpha=T["ridge"]).fit(scaler.transform(np.load(old/"mid.npy")), np.load(old/"deep.npy"))
    scores = {}
    flags = {}
    indexes = {}
    total = 0
    for tag in GROUPS:
        a = load(tag)
        check(read(REPORT/"audit.json")["packs"][tag]==digest(path(tag)), tag)
        ref, _ = reference(tag)
        scores[tag] = derive(a, ref, tag, (scaler,head))
        flags[tag] = a["success"] if tag in TAGS else a["fold"]==S["test"]
        indexes[tag] = a["ids"]
        total += len(a["ids"])
    checks = {}
    for p in ["","change_"]:
        df = pd.read_csv(REPORT/(p+"detail.csv"),encoding="utf-8")
        stats = pd.read_csv(REPORT/(p+"calibration.csv"),encoding="utf-8")
        for row in stats.itertuples():
            z = scores["normal"][row.method]
            offset = int(np.ceil((cal.sum()+1)*(1.0-row.alpha))) - 1
            cut = sorted(z[cal])[offset]
            common = sorted(z[test],reverse=True)[int(np.floor(test.sum()*row.alpha))]
            np.testing.assert_allclose([cut,common],[row.threshold,row.scan_cut],atol=1e-7,rtol=1e-6)
            check(row.fp==np.sum(z[test]>cut) and row.wrong_fp==np.sum(z[test&w]>cut), row.method)
            check(row.external_fp == np.sum(scores["external"][row.method]>cut),row.method)
            for rec in df[(df.method==row.method) & (df.alpha==row.alpha)].itertuples():
                pos = scores[rec.tag][row.method][flags[rec.tag]]
                neg = z[indexes[rec.tag]]
                err = neg[w[indexes[rec.tag]]]
                check(rec.tp==(pos>cut).sum() and rec.scan_tp==(pos>common).sum(),(rec.tag,row.method))
                np.testing.assert_allclose([rec.auc,rec.wrong_auc,rec.tpr,rec.scan_tpr],
                                           [manual(pos,neg), manual(pos,err), (pos>cut).mean(),
                                            (pos>common).mean()], atol=1e-9)
        checks[p+"detail"] = len(df)
        checks[p+"thresholds"] = len(stats)
    info = dict(inputs=total,packs=len(scores),checks=checks,script=digest(__file__),
                exact_tail_replay=tail_n, maximum_by_batch=differences,
                reports={p.name:digest(p) for p in REPORT.glob("*.csv")})
    write(REPORT/"verified.json",info)
    print("verified", total, "inputs", checks)


if __name__ == "__main__":
    main()
