"""Summarize frozen readouts on the same denominators as the first two experiments."""
from local86 import P, OUT, HERE, S, prev, np, indices, read, write, check, digest, save, SCORES
from calibrate86 import verified
from report85 import report


def collect():
    cuts=verified()
    meta=read(OUT/"evaluation.json")
    check(meta["code"]==digest(HERE/"evaluate86.py") and meta["lock"]==digest(OUT/"lock.json") and
          meta["prior"]==digest(prev.OUT/"evaluation.json"),"score version")
    packs={}
    for tag,rec in meta["groups"].items():
        file=OUT/"scores"/(tag+".npz")
        check(rec["sha"]==digest(file) and rec==read(file.with_suffix(".json")),tag)
        with np.load(file,allow_pickle=False) as f:
            packs[tag]=dict(f)
        check(len(packs[tag]["ids"])==rec["n"] and np.isfinite(packs[tag]["values"]).all(),tag)
    return packs,cuts,indices(packs["normal"]["values"],S["alpha"])


def main():
    files=report(*collect(),SCORES,save,P)
    write(OUT/"report.json",dict(source=digest(OUT/"evaluation.json"),code=digest(HERE/"report86.py"),
          files={k:digest(OUT/k) for k in files}))


if __name__=="__main__":
    main()
