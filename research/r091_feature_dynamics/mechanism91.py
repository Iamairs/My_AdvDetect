"""Offline explanations from frozen scores only. No new decisions or fitting."""
from compare91 import (Q, REF, TARGET, ROOT, load_scores, columns,
                       panels, summary_groups, equal_sides, check, read, save, digest, np)

GATES = ROOT/Q["runs"]["r095"]
SCALES = ROOT/Q["runs"]["r094"]
STAGES = [f"drift_{i:02}" for i in range(1, 10)]
TERMS = [k.replace("drift", "term") for k in STAGES]


def scale_agreement():
    lock, packs = load_scores(SCALES)
    file = SCALES/"observations.json"
    check(digest(file) == lock["files"][file.name], "scale observations")
    splits = read(file)["sets"]
    rows = []

    def add(group, pred):
        equal = pred == pred[:, -1:]
        rows.append(dict(group=group, n=len(pred), first=equal[:, 0].sum(),
                         all_frames=equal.all(1).sum(), first_rate=equal[:, 0].mean(),
                         all_rate=equal.all(1).mean()))
        return equal

    for k, info in splits.items():
        path = SCALES/(k+"_normal.npz")
        check(digest(path) == info["sha"], "normal observations")
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_allclose(add(k, z["choices"]).mean(0), info["agreement"])
    for tag, data in packs.items():
        add(tag, data["choices"])
    save(TARGET/"scale_agreement.csv", rows)
    print("Agreement", [(r["group"], r["first"], r["all_frames"], r["n"]) for r in rows[:5]])


def components(data):
    # b_i = b_(i-1) + e_i.  The three squared norms determine the cross term
    # in exactly the metric used by the locked detector.
    lock, packs = data
    file = GATES/"params.npz"
    check(digest(file) == lock["files"][file.name], "normalization units")
    with np.load(file, allow_pickle=False) as z:
        units = z["units"]
    rows, summary, matrices = [], [], {}
    for tag, pack in packs.items():
        drift = columns(data, tag, STAGES)
        add = columns(data, tag, TERMS) * units[None, :]
        previous = np.column_stack([np.zeros(len(drift)), drift[:, :-1]])
        cross = drift - previous - add
        norm = 2*np.sqrt(previous*add)
        np.testing.assert_allclose(cross[:, 0], 0, atol=1.e-10)
        check((np.abs(cross) <= norm + 1.e-8).all(), "Cauchy-Schwarz")
        check((norm[:, 1:] > 0).all(), "undefined angle")
        cos = cross[:, 1:] / norm[:, 1:]
        for k in range(9):
            rows.append(dict(group=tag, step=k+1, n=len(drift), median=np.median(drift[:, k]),
                             mean=drift[:, k].mean(), q25=np.quantile(drift[:, k], .25),
                             q75=np.quantile(drift[:, k], .75), new_power=add[:, k].mean(),
                             interaction=cross[:, k].mean(),
                             mean_cos=cos[:, k-1].mean() if k else "",
                             frac_opposed=(cross[:, k] < 0).mean() if k else ""))
        raw = add[:, 1:].sum(1)
        inter = cross[:, 1:].sum(1)
        net = drift[:, -1] - drift[:, 0]
        np.testing.assert_allclose(net, raw+inter, atol=1.e-10)
        # First six columns are means; medians are not additive.
        mat = np.column_stack([drift[:, 0], raw, inter, net, drift[:, -1], cos.mean(1)])
        matrices[tag] = mat
        summary.append(dict(group=tag, n=len(net), **dict(zip(
            ["entry", "new_power", "interaction", "net", "end", "mean_cos"], mat.mean(0))),
            fraction_rise=(net > 0).mean(), median_change=np.median(net),
            median_entry=np.median(drift[:, 0]), median_end=np.median(drift[:, -1])))
    save(TARGET/"gate_terms.csv", rows)
    save(TARGET/"gate_balance.csv", summary)
    return matrices


def pairs(data, matrices):
    lock, packs = data
    keys = STAGES + ["md_deep", "md_signed", "first_pair", "energy_09"]
    neg = columns(data, "normal", keys)
    root = packs["normal"]
    width = Q["match"]["each_side"]
    cut = np.sort(neg, axis=0)[-(int(REF["max_fpr"]*len(neg))+1)]
    limit = np.array([lock["cuts"][lock["methods"].index(k)] for k in keys])
    hits, rows = [], []
    for tag in packs:
        v = columns(data, tag, keys)
        for rule, thresh in [("roc5", cut), ("fixed", limit)]:
            s, e = v[:, 0] > thresh[0], v[:, 8] > thresh[8]
            hits.append(dict(group=tag, rule=rule, n=len(v), start=s.sum(), end=e.sum(),
                             gained=(~s & e).sum(), lost=(s & ~e).sum(), both=(s & e).sum(),
                             neither=(~s & ~e).sum()))
    save(TARGET/"gate_transitions.csv", hits)
    for match in ("entry", "entry_and_md", "entry_same_subset"):
        cases = {}
        for src, attack, tag in panels():
            v, m = columns(data, tag, keys), packs[tag]
            anchor = [0, keys.index("md_signed")] if match == "entry_and_md" else [0]
            i, j, w = equal_sides(v[:, anchor], neg[:, anchor], width)
            if match == "entry_same_subset":
                ax = [0, keys.index("md_signed")]
                subset = equal_sides(v[:, ax], neg[:, ax], width)[0]
                use = np.isin(i, subset)
                i, j, w = i[use], j[use], w[use]
                np.testing.assert_array_equal(i, subset)
            g = v[i, None, :] - neg[j]
            prob = (((g > 0) + .5*(g == 0))*w[:, :, None]).sum(1)
            np.testing.assert_allclose(prob[:, anchor], .5, atol=1.e-12)
            ref = (matrices["normal"][j]*w[:, :, None]).sum(1)
            cases[src, attack] = (len(v), (w > 0).sum(), prob, m["ids"][i], m["scene"][i],
                                  matrices[tag][i], ref, root["ids"][j[w > 0]])
        for src, attack, tags in [(s, k, [k]) for s, k, _ in panels()] + list(summary_groups()):
            sample = [cases[src, k] for k in tags]
            probs, ids, scenes, adv, clean, refs = [np.concatenate([r[t] for r in sample]) for t in range(2, 8)]
            row = dict(match=match, source=src, conditions=attack, n=sum(r[0] for r in sample),
                       matched=len(probs), pairs=sum(r[1] for r in sample), images=len(np.unique(ids)),
                       scenes=len(np.unique(scenes)), controls=len(np.unique(refs)))
            row.update(dict(zip(keys, probs.mean(0) if len(probs) else [None]*len(keys))))
            for side, value in [("adv", adv), ("clean", clean)]:
                for idx, name in enumerate(("entry", "new_power", "interaction", "net", "end", "mean_cos")):
                    row[side+"_"+name] = value[:, idx].mean() if len(probs) else None
            rows.append(row)
            if attack in ("eight", "pgd_8_255", "six") and len(probs):
                print(match, src, attack, row["matched"], row["pairs"],
                      np.round(100*probs.mean(0)[[0, 8, 10]], 2))
    save(TARGET/"gate_matched.csv", rows)



def paired_differences(data, matrices):
    """Compare to the original and repeat on identical images for the two attack sources."""
    lock, packs = data
    normal = packs["normal"]
    scenes, scene_index = np.unique(normal["scene"], return_inverse=True)
    spec = Q["other_pairs"]["bootstrap"]
    count = np.random.default_rng(spec["seed"]).multinomial(
        len(scenes), np.full(len(scenes), 1./len(scenes)), size=spec["repeats"])
    block = np.vstack([np.ones((1, len(scenes))), count])
    rows, curves, values = [], [], {}

    def matched(tag, ref):
        a, b = packs[tag], packs[ref]
        ids, i, j = np.intersect1d(a["ids"], b["ids"], return_indices=True)
        k = np.searchsorted(normal["ids"], ids)
        for field in ("ids", "label", "scene"):
            np.testing.assert_array_equal(a[field][i], b[field][j])
            np.testing.assert_array_equal(normal[field][k], a[field][i])
        if ref == "normal":
            check(len(i) == len(a["ids"]), "base missing")
        return i, j, k

    def record(tag, ref, n, images, nscenes, dist):
        out = dict(group=tag, reference=ref, n=n, images=images, scenes=nscenes)
        for col, sample in zip(["entry", "new_power", "interaction", "net", "end", "cos",
                                "fraction_higher_net", "fraction_less_cancellation"], dist.T, strict=True):
            lo, hi = np.quantile(sample[1:], [.025, .975])
            out.update({col: sample[0], col+"_low": lo, col+"_high": hi})
        np.testing.assert_allclose(dist[:, 0]+dist[:, 3], dist[:, 4], atol=1.e-8)
        np.testing.assert_allclose(dist[:, 1]+dist[:, 2], dist[:, 3], atol=1.e-8)
        rows.append(out)

    for tag in packs:
        if tag in ("normal", "external"):
            continue
        for ref in (["normal", tag.split("__")[1]] if "__" in tag else ["normal"]):
            i, j, k = matched(tag, ref)
            # Tiny paired strata can have an empty bootstrap replicate. They have
            # no role in the macro averages (which always use the normal reference).
            diff = matrices[tag][i] - matrices[ref][j]
            vec = np.column_stack([diff, diff[:, 3] > 0, diff[:, 2] > 0])
            agg = np.zeros((len(scenes), vec.shape[1]+1))
            np.add.at(agg, scene_index[k], np.column_stack([vec, np.ones(len(k))]))
            weighted = block @ agg
            valid = weighted[:, -1] > 0
            dist = weighted[valid, :-1]/weighted[valid, -1:]
            record(tag, ref, len(k), len(k), len(np.unique(scene_index[k])), dist)
            if ref == "normal":
                check(valid.all(), "empty individual bootstrap sample")
                values[tag] = (dist, k)
            x = columns(data, tag, STAGES)[i]
            y = columns(data, ref, STAGES)[j]
            for t in range(x.shape[1]):
                curves.append(dict(group=tag, reference=ref, step=t+1, n=len(k),
                                   median=np.median(x[:, t]), ref_median=np.median(y[:, t]),
                                   mean=x[:, t].mean(), ref_mean=y[:, t].mean(),
                                   higher=(x[:, t] > y[:, t]).mean(),
                                   median_delta=np.median(x[:, t]-y[:, t])))
    names = {(s, t): k for s, t, k in panels()}
    for src, group, tags in summary_groups():
        a = [values[names[src, name]] for name in tags]
        m = np.concatenate([p[1] for p in a])
        record(src+"__"+group, "normal", len(m), len(np.unique(m)), len(np.unique(scene_index[m])),
               np.mean([p[0] for p in a], axis=0))
    save(TARGET/"gate_paired.csv", rows)
    save(TARGET/"gate_paired_steps.csv", curves)



def same_inputs(data, matrices):
    """For each condition intersect IDs across all sources, with no detector retraining."""
    lock, packs = data
    normal = packs["normal"]
    columns_to_use = ["drift_01", "drift_09", "energy_09", "first_pair", "md_signed"]
    neg = columns(data, "normal", columns_to_use)
    cutoff = np.sort(neg, axis=0)[-(int(REF["max_fpr"]*len(neg))+1)]
    fixed = np.array([lock["cuts"][lock["methods"].index(k)] for k in columns_to_use])
    srcs = list(REF["sources"])
    names = {(s, t): k for s, t, k in panels()}
    rows = []
    for tag in REF["attacks"][:6]:
        keys = [names[s, tag] for s in srcs]
        ids = packs[keys[0]]["ids"]
        for key in keys[1:]:
            ids = np.intersect1d(ids, packs[key]["ids"])
        check(len(ids) > 0, tag)
        base = np.searchsorted(normal["ids"], ids)
        np.testing.assert_array_equal(normal["ids"][base], ids)
        for source, key in zip(srcs, keys, strict=True):
            r = packs[key]
            lookup = {v: i for i, v in enumerate(r["ids"])}
            pos = np.array([lookup[a] for a in ids])
            for field in ("ids", "scene", "label"):
                np.testing.assert_array_equal(r[field][pos], normal[field][base])
            diff = matrices[key][pos] - matrices["normal"][base]
            values = columns(data, key, columns_to_use)[pos]
            record = dict(source=source, attack=tag, n=len(ids), scenes=len(np.unique(r["scene"][pos])),
                          entry=diff[:, 0].mean(), new_power=diff[:, 1].mean(),
                          interaction=diff[:, 2].mean(), net=diff[:, 3].mean(),
                          greater_net=(diff[:, 3] > 0).mean(), end=diff[:, 4].mean(),
                          same=(r["choices"][pos] == r["pred"][pos, None]).all(1).sum())
            for j, k in enumerate(columns_to_use):
                record["hits_"+k] = (values[:, j] > cutoff[j]).sum()
                record["fixed_hits_"+k] = (values[:, j] > fixed[j]).sum()
            rows.append(record)
    save(TARGET/"gate_common.csv", rows)



def paths(data):
    """A rising group average does not require individual trajectories to be monotone."""
    lock, packs = data
    neg = packs["normal"]
    norm = columns(data, "normal", STAGES)
    c = np.sort(norm, axis=0)[-(int(REF["max_fpr"]*len(norm))+1)]
    matrix, control = [], []
    for src, attack, tag in panels():
        adv = packs[tag]
        x = columns(data, tag, STAGES)
        ix = np.searchsorted(neg["ids"], adv["ids"])
        np.testing.assert_array_equal(neg["ids"][ix], adv["ids"])
        y = norm[ix]
        win = x > y
        for mode, state in [("paired", win), ("alarm", x > c)]:
            start, end = state[:, 0], state[:, -1]
            delta = np.diff(state.astype(int), axis=1)
            rise, fall = (delta > 0).sum(1), (delta < 0).sum(1)
            check(np.array_equal(start.astype(int) + rise - fall, end.astype(int)), "transition counts")
            row = dict(source=src, attack=attack, group=tag, mode=mode, n=len(x), start=start.sum(),
                       end=end.sum(), new=(~start & end).sum(), lost=(start & ~end).sum(),
                       both=(start & end).sum(), stable_above=state.all(1).sum(),
                       once_and_stay=((rise == 1) & (fall == 0)).sum(),
                       recross=((rise > 0) & (fall > 0)).sum(), never=(~state.any(1)).sum())
            row.update({"stage_"+str(j): count for j, count in enumerate(state.sum(0))})
            matrix.append(row)
        diff = x - y
        change = np.diff(diff, axis=1)
        control.append(dict(source=src, attack=attack, n=len(x), group=tag,
                            all_gap_increases=(change > 0).all(1).sum(),
                            net_gap_increases=(diff[:, -1] > diff[:, 0]).sum(),
                            median_positive_steps=np.median((change > 0).sum(1))))
    save(TARGET/"gate_paths.csv", matrix)
    save(TARGET/"gate_path_changes.csv", control)


def overlap():
    """Compare errors with the static reference without taking a union as a detector."""
    cases = {"r091": ["pc_00", "pc_16", "pc_shift_16", "flow_16", "ae_16"],
             "r092": ["sparse_01", "sparse_16", "energy_16", "linear_16"],
             "r093": ["rate_16"], "r094": ["gru_08"],
             "r095": ["energy_09", "drift_01", "drift_09", "first_pair", "md_deep"]}
    rows = []
    for run, keys in cases.items():
        data = load_scores(ROOT/Q["runs"][run])
        all_keys = ["md_signed", *keys]
        baseline = columns(data, "normal", all_keys)
        cut = np.sort(baseline, axis=0)[-(int(REF["max_fpr"]*len(baseline))+1)]
        for tag, x in data[1].items():
            alarm = columns(data, tag, all_keys) > cut
            base = alarm[:, 0]
            for col, method in enumerate(keys, 1):
                sel = alarm[:, col]
                rows.append(dict(run=run, method=method, group=tag, n=len(x["ids"]),
                                 both=(base & sel).sum(), neither=(~base & ~sel).sum(),
                                 only_md=(base & ~sel).sum(), only_other=(~base & sel).sum()))
    save(TARGET/"overlap.csv", rows)


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    scale_agreement()
    data = load_scores(GATES)
    totals = components(data)
    pairs(data, totals)
    paired_differences(data, totals)
    same_inputs(data, totals)
    paths(data)
    overlap()


if __name__ == "__main__":
    main()
