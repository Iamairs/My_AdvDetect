"""Explain, offline, how actual clean/perturbed differences relate to a single-image probe.

All forward passes here are the original frozen classifier, with no extra views.
The paired quantities require unavailable references and never enter a detector.
"""
import sys
from pathlib import Path
import yaml
from scipy.stats import spearmanr

from mechanism91 import (ROOT, TARGET, GATES, STAGES, np, columns, load_scores, check,
                         read, save, digest, panels)
sys.path.insert(0, str(ROOT/"research"/"r093_activation_integration"))
from integrate93 import (Circuit, DEVICE, evaluation_inputs, load_group, old, hash_array,
                         torch, paced, write)

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE/"paired.yaml").read_text(encoding="utf-8"))
NAMES = yaml.safe_load((ROOT/CFG["reference"]).read_text(encoding="utf-8"))["stages"]
check(len(NAMES) == len(STAGES), "stages")


def align(meta, sample):
    ix = {k: j for j, k in enumerate(meta["ids"])}
    check(len(ix) == len(meta["ids"]), "duplicate ids")
    pos = np.array([ix[k] for k in sample["ids"]])
    for k in ("ids", "label", "scene"):
        np.testing.assert_array_equal(meta[k][pos], sample[k])
    return pos


@torch.inference_mode()
def distances(model, pace, base, changed, pred0, pred1):
    """Mean squared difference per activation, including all spatial locations."""
    values = []
    for i in range(0, len(base), CFG["batch_pairs"]):
        sl = slice(i, i + CFG["batch_pairs"])
        x = torch.from_numpy(np.concatenate([base[sl], changed[sl]])).to(DEVICE)
        with paced(pace):
            def mse(y):
                a, b = y.chunk(2)
                return (a-b).square().flatten(1).mean(1, dtype=torch.float64)
            d = [mse(x)]
            h = model.stem(x)
            d.append(mse(h))
            for block in model.blocks:
                h = block(h)
                d.append(mse(h))
            pred = model.net.fc(model.net.avgpool(h).flatten(1)).argmax(1)
            np.testing.assert_array_equal(pred.cpu().numpy(), np.r_[pred0[sl], pred1[sl]])
            values.append(torch.stack(d, 1).cpu().numpy())
    values = np.vstack(values)
    check(np.isfinite(values).all() and (values > 0).all(), "undefined gain")
    return values


def rankcorr(a, b):
    return float(spearmanr(a, b).statistic)


def positive_share(v):
    """Fraction of total positive increments carried by the largest one, per pair."""
    up = np.maximum(v, 0)
    valid = up.sum(1) > 0
    shares = up[valid].max(1) / up[valid].sum(1)
    return int(valid.sum()), float(np.median(shares))


def stages(d, tag):
    ratios = d[:, 2:]/d[:, 1:-1]
    top = ratios.max(1)/ratios.sum(1)
    return dict(group=tag, n=len(d), median_rms_255=np.median(np.sqrt(d[:, 0])*255),
                median_gain=np.median(d[:, -1]/d[:, 1]),
                mean_max_share=top.mean(), median_max_share=np.median(top),
                **{f"max_block_{i+1}": int((ratios.argmax(1) == i).sum()) for i in range(8)})


@torch.inference_mode()
def check_hooks(model, base, changed, expected):
    """Validate both the pairing and the reading point with the stock forward method."""
    pairs = np.stack((base, changed), axis=1).reshape(-1, *base.shape[1:])
    x = torch.from_numpy(pairs).to(DEVICE)
    measured = []
    def hook(module, inputs, output):
        v = output.detach().cpu().double().numpy()
        measured.append(np.mean(np.square(v[0::2]-v[1::2]), axis=(1, 2, 3)))
    handles = [b.register_forward_hook(hook) for b in [model.net.maxpool, *model.blocks]]
    try:
        model.classifier(x)
    finally:
        for h in handles:
            h.remove()
    actual = np.column_stack(measured)
    np.testing.assert_allclose(actual, expected[:, 1:], rtol=2e-3, atol=1e-11)
    return float(np.max(np.abs(actual/expected[:, 1:] - 1.)))


def sensitivity(tag, attack, source, group, scope, select, d, ctrl, r, w):
    """Compare MSE ratios with plain differences and paired orderings across depth."""
    actual, noise = d[select, 1:], ctrl[select, 1:]
    weights = w[:, select]
    weights = weights[weights.sum(1) > 0]
    weights /= weights.sum(1, keepdims=True)
    rel = actual/noise
    gain = rel[:, -1]/rel[:, 0]
    proxy = r[select]
    true = actual[:, -1]/actual[:, 0]
    out = dict(group=tag, attack=attack, source=source, control=group,
               scope=scope, n=len(actual), increasing=(np.diff(rel, axis=1) > 0).all(1).sum(),
               median_rising_blocks=np.median((np.diff(rel, axis=1) > 0).sum(1)),
               rho_motion=rankcorr(true, proxy[:, -1]-proxy[:, 0]),
               rho_end=rankcorr(true, proxy[:, -1]),
               positive=(gain > 1).sum())
    for name, y in [("actual", actual[:, -1]), ("noise", noise[:, -1]),
                    ("gap", actual[:, -1]-noise[:, -1]), ("entry_ratio", rel[:, 0]),
                    ("end_ratio", rel[:, -1]), ("gain_ratio", gain)]:
        q = np.quantile(y, [.05, .25, .5, .75, .95])
        for suffix, val in zip(("_p05", "_p25", "_p50", "_p75", "_p95"), q):
            out[name+suffix] = val
        order = np.argsort(y)
        cdf = np.cumsum(weights[:, order], axis=1)
        # Midpoint at exactly one half for an even number of replicated items.
        l = (cdf < .5-1.e-10).sum(1)
        h = (cdf < .5+1.e-10).sum(1)
        samples = .5*(y[order[l]]+y[order[h]])
        out[name+"_low"], out[name+"_high"] = np.quantile(samples, [.025, .975])
    for k in range(rel.shape[1]):
        out["relative_"+str(k)] = np.median(rel[:, k]/rel[:, 0])
    return out


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    data = load_scores(GATES)
    reg = read(GATES/"evaluation.json")
    check(reg["lock"] == digest(GATES/"lock.json"), "gate registry")
    model, reader = Circuit(), old.reader()
    pace, clean = reader.Pace(), reader.clean("normal")
    ref = data[1]["normal"]
    actual = clean[ref["ids"]]
    check(hash_array(actual) == reg["groups"]["normal"]["identity"]["pixels"], "clean pairing")
    raw = columns(data, "normal", STAGES)
    cfg = yaml.safe_load((ROOT/CFG["controls"]).read_text(encoding="utf-8"))
    check(cfg["noise"]["linf"] == "uniform" and cfg["noise"]["l2"] == "isotropic_gaussian", "controls")
    noise, summaries, layers, table, detail, sources = {}, [], [], [], [], {}
    for tag in CFG["control_groups"]:
        images, meta = load_group(reader, clean, tag)
        # Only controls for the existing evaluation IDs are paired. Some failed
        # DeepFool trials outside this population have no measurable feature change.
        key = tag.removeprefix("noise_")
        ids = ref["ids"] if key.isnumeric() else data[1][key]["ids"]
        i = np.flatnonzero(np.isin(meta["ids"], ids))
        check(len(i) == len(ids), "missing noise reference")
        selected = {k: meta[k][i] for k in ("ids", "pred", "label", "scene")}
        j = align(ref, selected)
        d = distances(model, pace, actual[j], images[i], ref["pred"][j], selected["pred"])
        noise[tag] = (selected, d)
        sources[tag] = dict(pixels=hash_array(images[i]), count=len(i))
        summaries.append(stages(d, tag))
        print(tag, len(i), "verified")
    attacks = {name: (src, a) for src, a, name in panels()}
    scopes, verification = [], {}
    common = {}
    for name, (src, a) in attacks.items():
        ids = data[1][name]["ids"]
        common[a] = np.intersect1d(common.get(a, ids), ids)
    scenes = np.unique(ref["scene"])
    spec = CFG["bootstrap"]
    boots = np.random.default_rng(spec["seed"]).multinomial(
        len(scenes), np.full(len(scenes), 1./len(scenes)), size=spec["repeats"])

    for tag, x, meta in evaluation_inputs(reader):
        check(hash_array(x) == reg["groups"][tag]["identity"]["pixels"], tag)
        if tag in ("normal", "external"):
            continue
        j = align(ref, meta)
        r = columns(data, tag, STAGES)
        gap = r - raw[j]
        dx = np.diff(gap, axis=1)
        cnt, concentration = positive_share(dx)
        if tag in noise:
            nm, dist = noise[tag]
            d = dist[align(nm, meta)]
            check(sources[tag]["pixels"] == hash_array(x), "noise identity")
        else:
            d = distances(model, pace, actual[j], x, ref["pred"][j], meta["pred"])
            summaries.append(stages(d, tag))
        gain = d[:, -1]/d[:, 1]
        motion = r[:, -1]-r[:, 0]
        detail.append(dict(group=tag, n=len(x), increases=(dx > 0).sum(), has_increase=cnt,
                           median_positive_steps=np.median((dx > 0).sum(1)), largest_share=concentration,
                           net_positive=(gap[:, -1] > gap[:, 0]).sum(), monotone=(dx > 0).all(1).sum(),
                           rho_actual_gain_vs_probe_change=rankcorr(gain, motion),
                           rho_actual_gain_vs_probe_end=rankcorr(gain, r[:, -1]),
                           rho_actual_end_vs_probe_end=rankcorr(d[:, -1], r[:, -1]),
                           rho_actual_gain_vs_paired_change=rankcorr(gain, gap[:, -1]-gap[:, 0])))
        if tag not in attacks:
            check(tag in CFG["targets"], tag)
            continue
        src, attack = attacks[tag]
        group = "noise_" + (attack if attack in ("cw", "deepfool") else attack.split("_")[-2])
        nm, dist = noise[group]
        control = dist[align(nm, meta)]
        verify = slice(0, 4)
        verification[tag] = check_hooks(model, actual[j][verify], x[verify], d[verify])
        if attack in ("cw", "deepfool"):
            diff_length = (np.sqrt(d[:, 0]) - np.sqrt(control[:, 0]))*128
            check(np.max(np.abs(diff_length)) < cfg["noise"]["absolute_tolerance"], "matched norm")
        ix = np.searchsorted(scenes, meta["scene"])
        b = boots[:, ix].astype(float)
        b = b[b.sum(1) > 0]
        b /= b.sum(1, keepdims=True)
        choices = {"all": np.ones(len(j), dtype=bool)}
        if attack not in ("cw", "deepfool"):
            choices["common"] = np.isin(meta["ids"], common[attack])
        for scope, selected in choices.items():
            scopes.append(sensitivity(tag, attack, src, group, scope, selected, d, control, r, b))

        def probability(a, c):
            return (a > c).astype(float) + .5*(a == c)
        win = probability(d, control)
        # Use the actual stem MSE, so the reference value equals 1 for each pair.
        u, v = d[:, 1:]/d[:, 1:2], control[:, 1:]/control[:, 1:2]
        adjusted = probability(u, v)
        np.testing.assert_allclose(adjusted[:, 0], .5)
        for k, name in enumerate(["pixels", *NAMES]):
            layers.append(dict(group=tag, source=src, attack=attack, control=group, n=len(d),
                               stage=k-1, layer=name, actual_median=np.median(d[:, k]),
                               noise_median=np.median(control[:, k]), actual_larger=win[:, k].mean(),
                               median_relative=np.median(d[:, k]/control[:, k]),
                               relative_larger=adjusted[:, k-1].mean() if k else "",
                               median_relative_gain=np.median(u[:, k-1]/v[:, k-1]) if k else ""))
        vals = np.column_stack([win[:, 1], win[:, -1], win[:, -1]-win[:, 1], adjusted[:, -1]])
        low, high = np.quantile(b @ vals, [.025, .975], axis=0)
        row = dict(group=tag, source=src, attack=attack, control=group, n=len(d),
                   scenes=len(np.unique(ix)), ordinary_changed=int((nm["pred"][align(nm, meta)] != ref["pred"][j]).sum()),
                   rms_adv=np.median(np.sqrt(d[:, 0]))*255, rms_control=np.median(np.sqrt(control[:, 0]))*255,
                   relative_gain=np.median(u[:, -1]/v[:, -1]))
        for k, key in enumerate(("entry", "end", "change", "gain")):
            row.update({key: vals[:, k].mean(), key+"_low": low[k], key+"_high": high[k]})
        table.append(row)
        print(tag, len(d), np.round(vals.mean(0)*100, 1), "rho", round(detail[-1]["rho_actual_gain_vs_probe_change"], 3))
    check(len(table) == 20 and len(layers) == 200 and len(detail) == 24, "condition count")
    for name, rows in (("true_layers", layers), ("true_relative", table),
                       ("true_concentration", summaries), ("true_proxy", detail), ("true_checks", scopes)):
        save(TARGET/(name+".csv"), rows)
    write(TARGET/"true_audit.json", dict(reference=reg["lock"], inputs=sources, max_relative_hook_gap=verification,
           code=digest(HERE/"paired91.py"), config=digest(HERE/"paired.yaml"),
           controls=digest(ROOT/CFG["controls"]), files={f.name: digest(f) for f in TARGET.glob("true_*.csv")}))


if __name__ == "__main__":
    main()
