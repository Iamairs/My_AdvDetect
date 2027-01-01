"""A separate three-input computation, for normal-only checks and inference with r100 locks."""
import argparse
from base100 import (np, torch, H, G, R, P, DEV, TARGETS, OUT, HERE, Source, setup, orbit,
                     check, digest, save, write, hash_array, check_x, paced)
from fit100 import load_normal, frozen
from orbit100 import Detector, Views, norm
from evaluate100 import recover
from tails88 import count_active


class Three:
    """Run an original image and only its two endpoints, never all 21 positions."""
    def __init__(self,src,name):
        self.src = src
        self.ds,self.name = src.ds,name
        self.lock = load_normal(self.ds,name)
        self.views = Views(self.ds)
        check(self.lock["identity"]==src.identity and self.lock["field"]==self.views.sha
              and self.lock["speed"]==self.views.speed_sha,"normal coordinates")
        self.net = Detector(src,name,self.views)

    def cutoff(self,mode):
        return self.lock["cuts"][self.lock["methods"].index(mode+"_3")]

    @torch.inference_mode()
    def endpoints(self,x,mode):
        check(mode in H["modes"],"coordinates")
        views = self.views
        fixed,z = views.prepare(x)
        if mode=="flow":
            ctx = views.field.context(fixed)
            z = views.field.encode(z,ctx)
        rot = orbit.Orbit.move(views,z,[1,G-1]).flatten(0,1)
        if mode=="flow":
            rot = views.field.decode(rot,tuple(v.repeat_interleave(2,dim=0) for v in ctx))
        pair = views.field.compose(torch.cat([fixed.repeat_interleave(2,dim=0),rot],1))
        return pair.clamp(0,1).reshape(len(x),x.shape[1],2,*x.shape[2:]).transpose(1,2)

    @torch.inference_mode()
    def displacement(self,x,mode):
        det = self.net
        changed = self.endpoints(x,mode)
        f0,base = det.embed(x)
        hp,logit = det.embed(changed.flatten(0,1))
        p0 = base.argmax(1)
        yp = logit.argmax(1).view(len(x),2)
        # Compute the mean of the three residuals directly, separate from the 21-view implementation.
        orig = (f0-det.means[p0])/det.sd
        endpoints = (hp.view(len(x),2,-1)-det.means[yp])/det.sd
        diff = (endpoints.sum(1)-2*orig)/3.
        return diff,torch.cat([p0[:,None],yp],1)

    @torch.inference_mode()
    def run(self,images,mode="flow",rare=None):
        check_x(images,self.ds)
        rows,labels = [],[]
        for x in torch.from_numpy(images).split(self.net.batch):
            with paced(self.src.pace):
                d,y = self.displacement(x.to(DEV),mode)
                parts = [norm(d@self.net.factor)]
                if rare is not None:
                    parts.extend([norm(d.masked_fill(rare,0.)@self.net.factor),
                                  norm(d[:,rare])/norm(d).clamp_min(1.e-20)])
                rows.append(torch.stack(parts,1).cpu().numpy())
                labels.append(y.cpu().numpy())
        score = np.concatenate(rows)
        check(np.isfinite(score).all(),"nonfinite three scores")
        return score,np.concatenate(labels)

    def detect(self,images,mode="flow"):
        readings,_ = self.run(images,mode)
        return readings[:,0],readings[:,0]>self.cutoff(mode)


@torch.inference_mode()
def trace(net,x,mode,flag,expected,standalone,identities,tag):
    """Replay the suspected batch with the stored layout and isolate classifier batch effects."""
    rows = []
    det = net.net
    for batch in np.unique(np.flatnonzero(flag)//det.batch):
        lo = int(batch*det.batch)
        block = slice(lo,lo+det.batch)
        with paced(net.src.pace):
            t = torch.from_numpy(x[block]).to(DEV)
            v,_,_ = net.views.generate(t,net.views.prepare(t),mode)
            pair = v[:,[0,-1]]
            h0,z0 = det.embed(t)
            h,z = det.embed(v.flatten(0,1))
            wide = h.reshape(len(t),G-1,-1)[:,[0,-1]]
            y = z.reshape(len(t),G-1,-1)[:,[0,-1]].argmax(2)
            narrow,pred = det.embed(pair.flatten(0,1))
            narrow = narrow.reshape_as(wide)
            torch.testing.assert_close(pred.argmax(1).view_as(y),y)
            def score(f):
                residual = (f-det.means[y])/det.sd
                d = (residual.sum(1)-2*(h0-det.means[z0.argmax(1)])/det.sd)/3.
                return norm(d@det.factor).cpu().numpy()
            original,small = score(wide),score(narrow)
            np.testing.assert_allclose(original,expected[block],rtol=.001,atol=.0005)
            gap = (wide-narrow).abs().flatten(1).amax(1).cpu().numpy()
            pixel = (pair-net.endpoints(t,mode)).abs().flatten(1).amax(1).cpu().numpy()
            for j in np.flatnonzero(flag[block]):
                rows.append(dict(dataset=net.ds,target=net.name,sample=tag,method=mode+"_3",id=identities[lo+j],
                       stored=expected[lo+j],full_batch=original[j],same_pixels_small_batch=small[j],
                       standalone=standalone[lo+j],max_feature_gap=gap[j],max_pixel_gap=pixel[j]))
    check(len(rows)==flag.sum(),"all differences traced")
    return rows


def inspect(net,differences):
    src,name,ds = net.src,net.name,net.ds
    mask = None
    if name=="vgg19":
        train,_ = src.images("fit")
        # Reuse the r088 normal-only definition of a rare channel, not a threshold fit on test errors.
        features = count_active(train,net.net.encoder)
        check(hash_array(features)==net.net.lock["fit"]["features"]["h"],"feature hashes")
        active = (features>0).sum(0)
        rare = (active>0) & (active<.01*len(features))
        mask = torch.tensor(rare,device=DEV)
        del train
    rows = []
    for tag in ["normal"]+(["external"] if name=="vgg19" and ds=="mstar" else []):
        ref,meta = recover(ds,name,name,tag)
        x = src.d.external()[ref["ids"]] if tag=="external" else src.images("normal")[0]
        check(hash_array(x)==meta["pixels"],"normal pixels")
        for mode in H["modes"]:
            val,y = net.run(x,mode,mask)
            pred = np.column_stack([ref["pred"],ref[mode+"_choices"][:,[0,-1]]])
            np.testing.assert_array_equal(pred,y)
            expected = ref["values"][:,net.lock["methods"].index(mode+"_3")]
            a = val[:,0]
            flag = ~np.isclose(a,expected,rtol=.001,atol=.0005)
            if flag.any():
                differences.extend(trace(net,x,mode,flag,expected,a,ref["ids"],tag))
            cut = net.cutoff(mode)
            f = a>cut
            np.testing.assert_array_equal(f,expected>cut)
            row = dict(dataset=ds,target=name,method=mode+"_3",sample=tag,n=len(a),
                       beyond_tolerance=flag.sum(),max_abs=np.abs(a-expected).max(),changed_decisions=(f!=(expected>cut)).sum(),fp=f.sum(),
                       rare=None,dead=None,median_share_fp=None,median_share_other=None,still_fp=None,new_fp=None)
            if mask is not None:
                b,w = val[:,1],val[:,2]
                row.update(rare=rare.sum(),dead=(active==0).sum(),median_share_fp=np.median(w[f]),
                           median_share_other=np.median(w[~f]),still_fp=((b>cut)&f).sum(),new_fp=((b>cut)&~f).sum())
            rows.append(row)
            print(ds,name,mode,tag,len(x),int(f.sum()),row["still_fp"],row["median_share_fp"],flush=True)
    return rows


if __name__=="__main__":
    setup()
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true",required=True)
    parser.parse_args()
    state = frozen()
    table,gaps = [],[]
    for ds,names in TARGETS.items():
        src = Source(ds)
        for name in names:
            table.extend(inspect(Three(src,name),gaps))
            torch.cuda.empty_cache()
    report = OUT/"对比"/"three.csv"
    save(report,table)
    tracefile = report.with_name("batch_differences.csv")
    if gaps:
        save(tracefile,gaps)
    write(report.with_suffix(".json"),dict(frozen=state,code=digest(HERE/"three100.py"),
           traced=len(gaps),trace=digest(tracefile) if gaps else None,
           verified=digest(report),source=digest(HERE.parent/"r088_cross_classifier"/"tails88.py")))
