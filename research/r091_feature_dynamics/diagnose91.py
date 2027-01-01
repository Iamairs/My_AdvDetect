"""Post-hoc attribution of the displacement gain. Never changes the original detector."""
import yaml

from inputs91 import (HERE, OUT, np, torch, FIELDS, read, write, digest, save, check, S, P,
                      calibrate, checked_groups, load_scores, flow, panels)
from run91 import setup, verify, N, mse
from report91 import report

Q = yaml.safe_load((HERE/"diagnostics.yaml").read_text(encoding="utf-8"))
DEST = OUT/"diagnostic"
KEYS = ["pc_shift_01", "pc_shift_16", "pc_00", "pc_16", "md_signed"]


@torch.no_grad()
def diagnostic(net, par, x):
    h, layer = [torch.as_tensor(x[k], dtype=torch.float64) for k in ("deep", "c3")]
    z = (h-par["deep_mean"]) / par["deep_sd"]
    y = (layer - par["c3_mean"]) / par["c3_sd"]
    occ = net[0](z)
    s = occ.sigmoid()
    slope = s * (1. + occ*(1. - s))
    origin = net(z) - y
    w, v = net[0].weight, net[2].weight
    step, low = par["step"], -h / par["deep_sd"]
    d = torch.zeros_like(z)
    un = torch.zeros_like(z)
    values = {}
    for i in range(1, N+1):
        # Independent recurrences, one with and one without the nonnegative feature constraint.
        def advance(t):
            residual = origin + ((t @ w.T)*slope) @ v.T
            return t - step * (((residual @ v)*slope) @ w)
        d, un = torch.maximum(advance(d), low), advance(un)
        values[f"fixed_shift_{i:02}"] = mse(d)
    values["unclipped_16"] = mse(un)
    return list(values), torch.stack(list(values.values()), dim=1).numpy()


def run():
    lock = verify()
    net, par = setup()[0]
    DEST.mkdir(parents=True, exist_ok=True)
    columns = [lock["methods"].index(k) for k in KEYS]
    data = flow.normal_sets()[0]
    names, rows = diagnostic(net, par, data["cal17"])
    with np.load(OUT/"source.npz", allow_pickle=False) as inp:
        cal = np.column_stack([rows, inp["cal17"][:, columns]])
    np.testing.assert_allclose(cal[:, 0], cal[:, len(names)], atol=1e-14, rtol=1e-10)
    full = names + KEYS
    write(DEST/"lock.json", dict(methods=full, cuts=calibrate(cal).tolist(),
          upstream=digest(OUT/"evaluation.json"), code=digest(HERE/"diagnose91.py"),
          spec=digest(HERE/"diagnostics.yaml")))
    folder = DEST / "scores"
    folder.mkdir(exist_ok=True)
    result = {}
    _, previous = load_scores(OUT)
    for tag, packet in checked_groups(lock["source_scenes"]):
        for k in FIELDS:
            np.testing.assert_array_equal(packet[k], previous[tag][k])
        _, extra = diagnostic(net, par, packet)
        combined = np.column_stack([extra, previous[tag]["values"][:, columns]])
        np.testing.assert_allclose(combined[:, 0], combined[:, len(names)], atol=1e-14, rtol=1e-10)
        file = folder / (tag+".npz")
        np.savez_compressed(file, values=combined, **{k: packet[k] for k in FIELDS})
        result[tag] = dict(sha=digest(file), n=len(combined))
    write(DEST/"evaluation.json", dict(lock=digest(DEST/"lock.json"), groups=result))
    report(DEST, Q)


def matched():
    lock, original = load_scores(OUT)
    _, frozen = load_scores(DEST)
    data = {tag: np.column_stack([original[tag]["values"], frozen[tag]["values"][:, N-1]])
            for tag in original}
    names = lock["methods"] + ["fixed_shift_16"]
    anchor = names.index(Q["initial"])
    comparator = [Q["initial"], *Q["comparators"], "fixed_shift_16"]
    cols = [names.index(k) for k in comparator]
    near = Q["neighbors_each_side"]
    normal = data["normal"]
    order = np.argsort(normal[:, anchor])
    rows = []
    for source, method, tag in panels():
        x = data[tag]
        idx = np.searchsorted(normal[order, anchor], x[:, anchor])
        ix = (idx >= near) & (idx <= len(order)-near)
        ii = order[idx[ix, None] + np.arange(-near, near)]
        gaps = x[ix][:, None, cols] - normal[ii][:, :, cols]
        score = (gaps > 0) + .5 * (gaps == 0)
        for j, key in enumerate(comparator):
            rows.append(dict(source=source, attack=method, method=key, n=len(x), selected=int(ix.sum()),
                             pairs=ii.size, above=float(score[:, :, j].mean()) if ii.size else ""))
    save(DEST/"matched.csv", rows)


if __name__ == "__main__":
    run()
    matched()
