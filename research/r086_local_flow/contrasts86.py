"""Explanatory controls for a frozen ablation, added after first evaluation."""
import csv

import yaml
from local86 import (HERE, OUT, C, P, Detector, prev, prior, base, check, digest, read, write,
                     np, torch, S, calibrate, indices, SCORES, local_ratio, held_class)
from calibrate86 import verified
from report86 import collect as initial

Q = yaml.safe_load((HERE/"contrasts.yaml").read_text(encoding="utf-8"))
DST = OUT / Q["output"]
NAMES = ["local_raw","local_transport","raw_deep","raw_shift","raw_center","raw_gaussian","raw_frozen",
         "raw_hidden","raw_mid","raw_zero","raw_one","raw_logits","md_signed","raw_center_one",
         "center_original_units","raw_uncorrected"]
ORIG = ["local_raw","local_transport","raw_deep","raw_shift","md_signed"]


def writer(name, rows):
    with (DST/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Explanations(Detector):
    def observations(self,a,b,signed,cls):
        n,m=cls.shape

        def group(q):
            return q.reshape(n,m,-1)

        def raw(q,one=False):
            q=group(q)
            ref=q[:,1] if one else q[:,1:].mean(1)
            return (q[:,0]-ref).square().mean(1)

        v=b-a
        x=(v-self.p["mu"])/self.p["sd"]
        c=self.p["means"][cls.flatten()]
        r=self.vector(x,cls)
        z=r/self.std["transport"]
        from_logits=self.classifier.backbone.fc(b)
        torch.testing.assert_close(from_logits.argmax(1).reshape(n,m),cls,rtol=0,atol=0)
        # The logit vector has no contribution from the common offset.
        logits=from_logits-from_logits.mean(1,keepdim=True)
        hidden=self.vector(x,torch.full_like(cls,prev.K))
        linear=self.analytic(x,cls)
        fixed=self.vector(x,held_class(cls))/self.std["transport"]
        no_noise=self.flow(x[:,None]*self.t,self.t,cls.reshape(-1,1))-x[:,None]
        ratio,numerator,spread=local_ratio(group(z))
        f=self.early
        q=(group(signed)[:,0]-f["signed_mu"])/f["signed_sd"] - f["signed_means"][cls[:,0]]
        md=((q@f["signed_inv"])*q).sum(1)
        shift=x-c
        raw_class=(v-(c*self.p["sd"]+self.p["mu"]))
        vals=dict(local_raw=numerator,local_transport=ratio,raw_deep=raw(b),raw_shift=raw(v),
                  raw_center=raw(shift),raw_gaussian=raw(linear),raw_frozen=raw(fixed),
                  raw_hidden=raw(hidden/self.std["marginal"]),raw_mid=raw(z[:,len(prev.TS)//2]),
                  raw_zero=raw(no_noise/self.std["transport"]),raw_one=raw(z,one=True),
                  raw_logits=raw(logits),md_signed=md,raw_center_one=raw(shift,one=True),
                  center_original_units=raw(raw_class),raw_uncorrected=raw(r))
        check(set(NAMES)==set(vals),"methods")
        # Distinguish the change with the original class fixed from the effect of switching labels.
        avg=group(z)
        hold=group(fixed)
        vec=avg[:,0]-avg[:,1:].mean(1)
        constant=hold[:,0]-hold[:,1:].mean(1)
        term=vec-constant
        return dict(values=torch.stack([vals[k] for k in NAMES],1),views=cls,
                    spread=spread,switch_size=term.square().mean(1),interaction=2*(constant*term).mean(1))


def same_group(q,ref):
    np.testing.assert_array_equal(q["views"],ref["views"])
    for name in ORIG:
        if name in SCORES:
            x=ref["values"][:,SCORES.index(name)]
        else:
            x=ref["dist_deep" if name=="raw_deep" else "dist_displacement"]
        np.testing.assert_allclose(q["values"][:,NAMES.index(name)],x,rtol=1.e-5,atol=1.e-9)


def spec():
    return dict(base=digest(OUT/"lock.json"),code={k:digest(HERE/k) for k in
                ("contrasts.yaml","contrasts86.py")},methods=NAMES)


def locked():
    verified()
    record=read(DST/"lock.json")
    check(record["spec"]==spec() and record["source"]==digest(DST/"cal17.npz"),"control identity")
    with np.load(DST/"cal17.npz",allow_pickle=False) as f:
        cuts=calibrate(f["values"])
    np.testing.assert_array_equal(cuts,record["cuts"])
    return cuts


def prepare(model,d,pace):
    if (DST/"lock.json").exists():
        return locked()
    verified()
    src=model.run(d.clean("cal17"),pace)
    with np.load(OUT/"cal17.npz",allow_pickle=False) as prior_data:
        same_group(src,prior_data)
    cuts=calibrate(src["values"])
    check(((src["values"]>cuts).sum(0)==19).all(),"calibration hits")
    DST.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(DST/"cal17.npz",**src)
    write(DST/"lock.json",dict(spec=spec(),cuts=cuts.tolist(),source=digest(DST/"cal17.npz")))
    return locked()


def main():
    from evaluate86 import pixels,transfer_manifest,hash_array,FIELDS
    model=Explanations()
    d=base.old.reader()
    pace=d.Pace()
    cuts=prepare(model,d,pace)
    original,_,_=initial()
    normal=d.clean("normal")
    manifest=transfer_manifest(d)
    source=read(OUT/"evaluation.json")["groups"]
    groups={}
    (DST/"scores").mkdir(exist_ok=True)
    binding=dict(lock=digest(DST/"lock.json"),prior=digest(OUT/"evaluation.json"),
                 runner=digest(HERE/"evaluate86.py"))

    def save_group(tag,meta,x,obs):
        file=DST/"scores"/(tag+".npz")
        np.savez_compressed(file,**obs,**{k:meta[k] for k in FIELDS})
        groups[tag]=dict(sha=digest(file),n=len(x),pixels=hash_array(x),link=binding)
        write(file.with_suffix(".json"),groups[tag])
        print(tag,len(x),"verified, peak",pace.maximum,flush=True)

    for tag,ref in original.items():
        path=DST/"scores"/(tag+".npz")
        if path.with_suffix(".json").exists():
            meta=read(path.with_suffix(".json"))
            check(meta["link"]==binding and digest(path)==meta["sha"],tag)
            groups[tag]=meta
            if tag not in Q["quantized"]:
                continue
        x=pixels(tag,ref,d,normal,manifest)
        check(hash_array(x)==source[tag]["pixels"],tag)
        if tag not in groups:
            obs=model.run(x,pace)
            same_group(obs,ref)
            save_group(tag,ref,x,obs)
        if tag in Q["quantized"]:
            grid=Q["quantization_grid"]
            rounded=np.rint(x*grid).astype(np.float32)/grid
            obs8=model.run(rounded,pace)
            other={**ref,"pred":obs8["views"][:,0]}
            save_group(tag+"_8bit",other,rounded,obs8)
    write(DST/"evaluation.json",dict(**binding,groups=groups))


if __name__=="__main__":
    main()
