"""Re-use the r086 sampler with completely frozen r087 representations."""
import sys
import time

import yaml

from common87 import HERE, ROOT, OUT, DIMS, base, np, torch, check, read, write, digest
from calibrate87 import frozen
from checks87 import FIELDS, bind, lock, store_group, summarize

Q = yaml.safe_load((HERE / "local.yaml").read_text(encoding="utf-8"))
DEST = OUT / Q["output"]
sys.path.insert(0, str(ROOT / Q["reference"]))
import local86 as local
import contrasts86 as ref
import replay86 as compact
from evaluate86 import pixels, transfer_manifest, hash_array


NAMES = ["ordered_feature", "ordered_logits", "ordered_gap", "ordered_reconstruction",
         "raw_deep", "raw_logits", "raw_gap", "ordered_8", "ordered_256", "ordered_one",
         "pca_feature", "pca_logits", "pca_gap", "shuffle_feature", "full_256",
         "ordered_logits_256", "ordered_gap_256", "previous_neural", "previous_ridge"]


def gpu(a):
    return torch.as_tensor(a, dtype=torch.float32, device=local.DEVICE)


def gap(z, label):
    idx = label.expand(*z.shape[:-1], 1)
    return z.gather(-1, idx) - z.scatter(-1, idx, -torch.inf).amax(-1, keepdim=True)


class LocalCodec(local.Detector):
    def __init__(self, args):
        local.prior.setup(local.A["seed"])
        self.classifier = local.prior.checked_model()
        self.sampler = local.learned(local.A["seed"], local.A["name"])
        self.draws = local.plans(local.DEVICE)["proj"]
        nets, p, units = args
        self.nets = {k: v.float().to(local.DEVICE) for k, v in nets.items() if k != "distill"}
        self.p = {k: gpu(p[k]) for k in ("center", "scale", "pca")}
        self.order = torch.as_tensor(p["order"], device=local.DEVICE)
        self.units = {k: gpu(v) for k, v in units.items() if not k.endswith(("precision", "center"))}
        torch.testing.assert_close(self.classifier.backbone.fc.weight, gpu(p["weight"]), rtol=0., atol=0.)
        torch.testing.assert_close(self.classifier.backbone.fc.bias, gpu(p["bias"]), rtol=0., atol=0.)

    def observations(self, a, b, signed, cls):
        n, m = cls.shape
        check(m == Q["draws"] + 1, "views")
        winner = cls[:, 0, None, None, None]
        head = self.classifier.backbone.fc
        original = head(b).reshape(n, m, 1, -1)
        torch.testing.assert_close(original.argmax(-1).squeeze(-1), cls, atol=0, rtol=0)
        original_gap = gap(original, winner)

        def compare(t, single=False):
            r = t.reshape(n, m, t.shape[-2], t.shape[-1])
            reference = r[:, 1] if single else r[:, 1:].mean(1)
            return (r[:, 0] - reference).square().mean(-1)

        def center(v):
            return v - v.mean(-1, keepdim=True)

        vals = dict(raw_deep=compare(b[:, None])[:, 0], raw_logits=compare(center(original))[:, 0],
                    raw_gap=compare(original_gap)[:, 0])
        x = (b - self.p["center"]) / self.p["scale"]
        aux = {}
        basis = self.p["pca"]
        coeff = x @ basis
        for name in ("ordered", "pca", "shuffle", "full"):
            if name == "pca":
                rec = torch.stack([coeff[:, :d] @ basis[:, :d].T for d in DIMS], 1)
            elif name == "shuffle":
                rec = self.nets["ordered"](x, order=self.order)
            else:
                rec = self.nets[name](x, full=(name == "full"))
            diff = x[:, None] - rec
            if name == "full":
                vals["full_256"] = compare(diff)[:, 0]
                continue
            feature = compare(diff) / self.units[name+"_feature"]
            vals[name+"_feature"] = feature.mean(1)
            if name == "shuffle":
                torch.testing.assert_close(feature[:, -1], vals["ordered_256"])
                continue
            restored = head(rec * self.p["scale"] + self.p["center"]).reshape(n, m, len(DIMS), -1)
            logits = compare(center(original - restored)) / self.units[name+"_logits"]
            changes = compare(original_gap - gap(restored, winner)) / self.units[name+"_gap"]
            vals[name+"_logits"], vals[name+"_gap"] = logits.mean(1), changes.mean(1)
            aux.update({name+"_path": feature, name+"_z": logits, name+"_g": changes})
            if name == "ordered":
                vals.update(ordered_8=feature[:, 0], ordered_256=feature[:, -1],
                            ordered_logits_256=logits[:, -1], ordered_gap_256=changes[:, -1],
                            ordered_one=(compare(diff, True) / self.units[name+"_feature"]).mean(1),
                            ordered_reconstruction=compare(rec).mean(1))
        check(set(vals) == set(NAMES[:-2]), "readouts")
        return dict(values=torch.stack([vals[k] for k in NAMES[:-2]], 1), views=cls, **aux)


def attach(obs, raw, packed):
    np.testing.assert_array_equal(obs["views"], raw["views"])
    np.testing.assert_array_equal(obs["views"], packed["views"])
    for name in ("raw_deep", "raw_logits"):
        np.testing.assert_allclose(obs["values"][:, NAMES.index(name)], raw["values"][:, ref.NAMES.index(name)],
                                   rtol=Q["reference_tolerance"], atol=1.e-9)
    obs["values"] = np.column_stack([obs["values"], raw["values"][:, ref.NAMES.index("local_raw")],
                                     packed["values"][:, compact.METHODS.index("ridge")]])


def validate(obs):
    for key in ("ordered", "pca"):
        for field, metric in (("_path", "_feature"), ("_z", "_logits"), ("_g", "_gap")):
            np.testing.assert_allclose(obs[key+field].mean(1), obs["values"][:, NAMES.index(key+metric)],
                                       rtol=1.e-6)
    for j in (0, -1):
        np.testing.assert_array_equal(obs["ordered_path"][:, j], obs["values"][:, NAMES.index("ordered_"+str(DIMS[j]))])


def prepare(model):
    before = ref.locked()
    record = read(compact.FOLDER / "lock.json")
    check(record["source_scores"] == digest(compact.FOLDER / "cal17.npz"), "r086 calibration")
    signature = bind("local87.py", "local.yaml")
    signature.update(ref=digest(ref.DST / "lock.json"), compact=digest(compact.FOLDER / "lock.json"),
                     loader=digest(local.HERE / "evaluate86.py"))
    if not (DEST / "lock.json").exists():
        d = local.prior.source_data()
        result = model.run(d.clean("cal17"), d.Pace())
        with np.load(ref.DST / "cal17.npz", allow_pickle=False) as raw, np.load(
                compact.FOLDER / "cal17.npz", allow_pickle=False) as packed:
            attach(result, raw, packed)
        validate(result)
        lock(DEST, signature, NAMES, **result)
    cuts = lock(DEST, signature, NAMES)
    np.testing.assert_array_equal(cuts[-2:], [before[ref.NAMES.index("local_raw")],
                                  record["cuts"][compact.METHODS.index("ridge")]])
    print("local locked", cuts[:3], flush=True)
    return cuts


def main():
    from explain86 import collect as prior_scores
    model = LocalCodec(frozen()[0])
    cuts = prepare(model)
    link = dict(lock=digest(DEST / "lock.json"), previous=digest(ref.DST / "evaluation.json"),
                compact=digest(compact.FOLDER / "evaluation.json"), reference=digest(OUT / "evaluation.json"))
    if not (DEST / "evaluation.json").exists():
        ref_data = prior_scores()[0]
        compact_data = compact.collect()[0]
        groups = {}
        (DEST / "scores").mkdir(exist_ok=True)
        d = base.old.reader()
        normal = d.clean("normal")
        manifest = transfer_manifest(d)
        hashes = read(ref.DST / "evaluation.json")["groups"]
        pace = d.Pace()
        for tag, raw in ref_data.items():
            path = DEST / "scores" / (tag+".npz")
            if path.with_suffix(".json").exists():
                old = read(path.with_suffix(".json"))
                check(old["link"] == link and digest(path) == old["sha"], tag)
                groups[tag] = old
                continue
            packed = compact_data[tag]
            with np.load(OUT / "scores" / (tag+".npz"), allow_pickle=False) as orig:
                for k in FIELDS:
                    np.testing.assert_array_equal(raw[k], orig[k])
                    np.testing.assert_array_equal(raw[k], packed[k])
            x = pixels(tag, raw, d, normal, manifest)
            check(hash_array(x) == hashes[tag]["pixels"], tag)
            start = time.perf_counter()
            obs = model.run(x, pace)
            seconds = time.perf_counter() - start
            attach(obs, raw, packed)
            validate(obs)
            groups[tag] = store_group(DEST, obs, raw, tag, link, pixels=hash_array(x),
                                      seconds=seconds, peak=pace.maximum)
            print(tag, len(x), "fixed hits", (obs["values"] > cuts).sum(0)[:4],
                  "s", round(seconds, 2), "peak", pace.maximum, flush=True)
        write(DEST / "evaluation.json", dict(link=link, groups=groups))
    summarize(DEST, NAMES, Q, cuts, link, validate)


if __name__ == "__main__":
    main()
