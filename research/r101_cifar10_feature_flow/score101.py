"""Apply the published project readouts to one frozen CIFAR ResNet18. No per-image fitting."""
import sys
from base101 import (P, DS, NAME, OLD, R, REF, N, FIT, HERE, OUT, DEV, origin, local, orig, cond, fit88,
                     np, torch, score84, score85, shape85, contrasts86, pack86, digest, write, read, save,
                     code, arrays, cuts, check, checked, first, load_features, paced)
from fit101 import load, fitted
sys.path.insert(0,str(HERE.parent/"r091_feature_dynamics"))
import run91
import calibrate85

PARAM = OUT/"statistics.npz"
CAL = OUT/"calibration.npz"
LOCK = OUT/"lock.json"


def signature():
    files = code("fit101.py","score101.py")
    for file in ("run91.py","inputs91.py","protocol.yaml"):
        path = HERE.parent/"r091_feature_dynamics"/file
        files[path.relative_to(HERE.parents[1]).as_posix()] = digest(path)
    return dict(code=files,fit=digest(FIT/"fit.json"),reference=digest(OLD/"lock.json"))


def locked():
    info = read(LOCK)
    fitted()
    check(signature()==info["signature"],"detection code changed")
    checked(info,OUT)
    cal = arrays(CAL)
    np.testing.assert_array_equal(cuts(cal["values"],True),info["cuts"])
    return info


def as_tensor(v):
    return torch.as_tensor(v,device=DEV,dtype=torch.float32)


def column_names(scores,keys):
    return {key:scores[:,i] for i,key in enumerate(keys)}


def combine(base,update):
    # Repeated controls from different implementations must be numerically consistent.
    for k,v in update.items():
        if k in base:
            np.testing.assert_allclose(base[k],v,rtol=.001,atol=1.e-6,err_msg=k)
        else:
            base[k] = v


def integrate(old,params,a,b):
    p = {k:torch.from_numpy(params[k]) for k in ("center","scale")}
    packs = []
    for j in range(0,len(a),run91.P["batch"]):
        s = slice(j,j+run91.P["batch"])
        sub = {}
        run91.transport(old["flow"],old["regression"],p,torch.from_numpy(a[s]),torch.from_numpy(b[s]),sub)
        packs.append(sub)
    return {k:torch.cat([o[k] for o in packs]).numpy() for k in packs[0]}


def single(nets,par,prior,var,shape,row):
    old,oldpar = prior
    first_row = first(row)
    a,b = orig.endpoints(first_row)
    one = score84.score(old,oldpar,first_row)
    two = score85.score(nets,par,prior,var,first_row)
    y = row["z"][:,0].argmax(1)
    np.testing.assert_array_equal(two["pred_check"],y)
    calibrate85.crosscheck(two["values"],one["values"])
    vals = column_names(one["values"],score84.SCORES)
    vals["ridge_start"] = vals.pop("ridge")  # r086 ridge measures a different quantity.
    second = column_names(two["values"],score85.SCORES)
    second["transport_mid"] = second.pop("middle")
    combine(vals,second)
    forms = column_names(shape85.score(two,shape),shape85.NAMES)
    # 'original' here is the channel-normalized five-position prediction loss.
    np.testing.assert_allclose(forms.pop("original"),vals["channel_mse"])
    combine(vals,forms)
    dyn = integrate(old,oldpar,a,b)
    for x,z in (("reg","regression"),("flow_01","start"),("back_01","end")):
        np.testing.assert_allclose(dyn.pop(x),vals[z],rtol=1.e-9,atol=1.e-12)
    combine(vals,{**dyn,"flow_01":vals["start"],"back_01":vals["end"]})
    aux = dict(curve_original=one["mse"],curve_conditional=two["transport"],
               speed=np.sqrt(np.mean((b-a)**2,1)),dev_error=vals["expected_mse"])
    return vals,aux


class SameImage(contrasts86.Explanations):
    """Run r086's original and compact scores with the r088 RGB sampler, sharing all nine features."""
    def __init__(self,nets,par,prior,var,model):
        import copy
        old,oldpar = prior
        self.classifier = model
        self.flow = copy.deepcopy(nets["transport"]).float().to(DEV)
        self.original = copy.deepcopy(old["flow"]).float().to(DEV)
        self.p = {k:as_tensor(par[k]) for k in ("mu","sd","means","within_basis","within_attenuation")}
        self.early = {k:as_tensor(oldpar[k]) for k in ("center","scale","signed_mu","signed_sd",
                                                       "signed_means","signed_inv")}
        self.t = as_tensor(cond.TS)[None,:,None]
        self.u = as_tensor(orig.TIMES)[None,:,None]
        self.std = {k:as_tensor(v).sqrt() for k,v in var.items()}
        self.noise = as_tensor(cond.pairs(cond.F["score_noise_seed"]))
        self.matrices = {k:as_tensor(v) for k,v in pack86.matrices(par,var["gaussian"]).items()}
        self.reference = {k:as_tensor(v) for k,v in arrays(OLD/"params.npz").items()}

    def read_chunk(self,row,sl):
        a,b,s,z = [as_tensor(row[k][sl]).flatten(0,1) for k in ("early","deep","signed","z")]
        n,m = row["deep"][sl].shape[:2]
        y = z.argmax(1).view(n,m)
        main = local.Detector.observations(self,a,b,s,y)
        ctrl = super().observations(a,b,s,y)
        def host(group):
            return {k:v.cpu().numpy() for k,v in group.items()}
        contrasts86.same_group(host(ctrl),host(main))
        initial = column_names(main["values"],local.SCORES)
        cols = column_names(ctrl["values"],contrasts86.NAMES)
        v = ((b-a-self.p["mu"])/self.p["sd"]).view(n,m,-1)
        d = v-self.p["means"][y]
        delta = d[:,0]-d[:,1:].mean(1)
        for key,q in self.matrices.items():
            initial[key] = ((delta@q)*delta).sum(1)
        torch.testing.assert_close(cols["raw_gaussian"],initial["matrix"],rtol=.001,atol=1.e-7)
        torch.testing.assert_close(cols["raw_center"],delta.square().mean(1))
        initial["uncentered"] = (v[:,0]-v[:,1:].mean(1)).square().mean(1)
        # Same-image last-layer comparator, matching r088 even on new transfer inputs.
        h = b.view(n,m,-1)
        t = (h-self.reference["h_means"][y])/self.reference["h_sd"]
        diff = t[:,0]-t[:,1:].mean(1)
        initial["within_md"] = ((diff@self.reference["h_precision"])*diff).mean(1)
        stable = (y==y[:,:1]).all(1)
        torch.testing.assert_close(cols["local_raw"][stable],cols["raw_frozen"][stable],atol=1e-6,rtol=1e-5)
        values = {**initial,**cols}
        return {k:v.cpu().numpy() for k,v in values.items()},ctrl["spread"].cpu().numpy()

    def read_all(self,row,pace):
        packs = []
        for j in range(0,len(row["early"]),R["images"]):
            with paced(pace):
                packs.append(self.read_chunk(row,slice(j,j+R["images"])))
        return ({k:np.concatenate([p[k] for p,v in packs]) for k in packs[0][0]},
                np.concatenate([v for p,v in packs]))


def models():
    nets,p,q,ref = load()
    return {k:nets[k] for k in ("transport","scale")},q,({k:nets[k] for k in ("flow","regression")},p)


class Measurement:
    def __init__(self,encoder,stats):
        self.src = encoder.src
        self.nets,self.par,self.prior = models()
        self.var = {k:stats["var_"+k] for k in score85.NORM_KEYS}
        self.shape = {k[4:]:v for k,v in stats.items() if k.startswith("log_")}
        self.same = SameImage(self.nets,self.par,self.prior,self.var,encoder.model)

    @torch.inference_mode()
    def run(self,features):
        vals,aux = single(self.nets,self.par,self.prior,self.var,self.shape,features)
        multi,spread = self.same.read_all(features,self.src.pace)
        combine(vals,multi)
        views = features["z"].argmax(2)
        aux.update(views=views,rms=features["rms"],spread_transport=spread,values=np.column_stack(list(vals.values())))
        check(np.isfinite(aux["values"]).all(),"finite scores")
        return list(vals),aux

def calibrate():
    from base101 import normal_source,Encoder
    if LOCK.exists():
        return locked()
    load_features()
    sign = signature()
    src,sampler,ref = normal_source()
    enc = Encoder(src,sampler)
    nets,par,prior = models()
    dev = first(arrays(FIT/"dev.npz"))
    var = score85.scales(nets,par,prior,dev)
    shape = shape85.fit(score85.score(nets,par,prior,var,dev))
    params = {"var_"+k:v for k,v in var.items()}
    params.update({"log_"+k:v for k,v in shape.items()})
    np.savez(PARAM,**params)
    cal = arrays(FIT/"cal17.npz")
    for k,v in enc.head().items():
        np.testing.assert_array_equal(prior[1][k],v)
    det = Measurement(enc,params)
    names,scores = det.run(cal)
    reference = arrays(OLD/"cal.npz")
    np.testing.assert_array_equal(cal["ids"],reference["ids"])
    j = names.index("within_md")
    np.testing.assert_allclose(scores["values"][:,j],reference["values"][:,ref["link"]["names"].index("within_md")],
                               rtol=1e-5,atol=1e-7)
    t = cuts(scores["values"],True)
    check(np.isclose(t[j],ref["cutoffs"][0],rtol=1e-5),"r088 cutoff")
    check(len(names)==len(set(names)) and set(P["focus"]+P["controls"])-{"flow_3","scaled_3"}<=set(names),
          "method coverage")
    # Independent single-image replay through sampler, encoder, flow and threshold.
    x,meta = src.images("cal17")
    idx = np.linspace(0,len(x)-1,R["smoke"],dtype=int)
    spot = []
    for i in idx:
        keys,test = det.run(enc.extract(x[i:i+1],True))
        check(keys==names,"single measurement")
        np.testing.assert_array_equal(scores["views"][i:i+1],test["views"])
        a,b = scores["values"][i],test["values"][0]
        np.testing.assert_allclose(a,b,rtol=.002,atol=5e-5)
        np.testing.assert_array_equal(a>t,b>t)
        spot.append(dict(id=int(cal["ids"][i]),max_abs=float(np.max(np.abs(a-b)))))
    print("single-image decisions",len(spot),flush=True)
    np.savez_compressed(CAL,**scores,**{k:cal[k] for k in ("ids","scene","label")})
    hits = (scores["values"]>t).sum(0)
    check(max(hits)<=49,"normal calibration")
    check(signature()==sign,"readout changed")
    write(LOCK,dict(signature=sign,methods=names,cuts=t.tolist(),hits=hits.tolist(),
          files={f.name:digest(f) for f in (PARAM,CAL)},checks=spot))
    return locked()


if __name__=="__main__":
    info = calibrate()
    print("Measurements",len(info["methods"]),"calibration alarms",set(info["hits"]))
    print("Locked",digest(LOCK))
