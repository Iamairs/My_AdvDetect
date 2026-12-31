"""Offline, paired diagnosis of the already fixed scores; no crossed scores for detection."""
from model82 import OUT, HERE, np, read, write, digest, score, check
from pixel82 import setup, frozen, predict, prepare, Cooler
from report82 import collect, panels, save


def stored(tag):
    with np.load(OUT/"scores"/(tag+".npz"), allow_pickle=False) as d:
        return d["blocks"], d["signed"], d["pred"]


def main():
    setup()
    net, par, rms, _ = frozen()
    cool = Cooler()
    methods, _, packs = collect()
    base = packs["normal"]
    b0, z0, p0 = stored("normal")
    loc = {v:i for i,v in enumerate(base["ids"])}
    rows = []
    for src, tag, key in panels():
        a = packs[key]
        i = [loc[j] for j in a["ids"]]
        b1, z1, p1 = stored(key)
        # 00 and 11 are real observations. 01 and 10 are diagnostics only.
        b = np.r_[b0[i], b1]
        z, pred = np.r_[z1, z0[i]], np.r_[p1, p0[i]]
        linear = score(b, {"signed":z, "pred":pred}, par)[:,0]
        pixel = predict(net, prepare(b, z, par, rms)[0], cool)[:,0]
        for k, vals in [(0,linear), (4,pixel)]:
            s00 = base["values"][i,k]
            s11 = a["values"][:,k]
            s01, s10 = np.split(vals,2)
            total = s11-s00
            feature = s01-s00
            image = s10-s00
            inter = s11+s00-s10-s01
            np.testing.assert_allclose(total, feature+image+inter, atol=1e-10)
            data = dict(method=methods[k], source=src, attack=tag, n=len(s00),
                        n_larger=int(sum(s11>s00)), n_feature_higher=int(sum(s01>s00)),
                        n_image_higher=int(sum(s10>s00)), n_larger_feature_effect=int(sum(abs(feature)>abs(image))))
            for name, v in [("real_change",total), ("feature_only",feature), ("image_only",image),
                            ("interaction",inter)]:
                data[name+"_mean"] = float(np.mean(v))
                data[name+"_median"] = float(np.median(v))
            rows.append(data)
            if src=="resnet18":
                print(methods[k], tag, "delta,feature,image,interaction",
                      np.round([np.mean(x) for x in (total,feature,image,inter)],6),
                      "larger", data["n_larger_feature_effect"])
    check(len(rows) == len(panels())*2, "rows")
    save("crossed.csv", rows)
    write(OUT/"crossed.json",dict(code=digest(HERE/"cross82.py"), scores=digest(OUT/"crossed.csv"),
          evaluation=digest(OUT/"pixel"/"evaluation.json"), peak=cool.peak, cooling=cool.paused))


if __name__ == "__main__":
    main()
