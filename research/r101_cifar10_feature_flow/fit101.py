"""Run the same r084 / r085 fits on normal CIFAR-10 endpoints. Keep all outputs local."""
from unittest.mock import patch
from base101 import (HERE, P, R, N, REF, FIT, OLD, np, torch, origin, orig, cond, fit84, fit85, code,
                     arrays, check, checked, save, digest, read, write, first, load_features)


def signature():
    return dict(code=code("fit101.py"),source=digest(FIT/"features.json"))


def fitted():
    rec = read(FIT/"fit.json")
    check(rec["signature"]==signature(),"training binding")
    checked(rec,FIT)
    return rec


def load():
    rec = fitted()
    nets = {}
    for k,cls in (("flow",orig.Velocity),("regression",orig.Velocity),("scale",cond.ErrorScale),
                  ("transport",cond.Transport)):
        net = cls()
        net.load_state_dict(torch.load(FIT/(k+".pt"),map_location="cpu",weights_only=True))
        nets[k] = net.eval().double().requires_grad_(False)
    return nets,arrays(FIT/"original.npz"),arrays(FIT/"conditional.npz"),rec


def train():
    if (FIT/"fit.json").exists():
        return fitted()
    features = load_features()
    st = signature()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(orig.T["threads"])
    data = {k:first(arrays(FIT/(k+".npz"))) for k in ("fit","dev")}
    head = arrays(FIT/"head.npz")
    all_ids = np.concatenate([q["ids"] for q in data.values()])
    check(len(set(all_ids))==N["fit"]+N["dev"],"split")
    par = orig.fit_baselines(data["fit"],head,all_ids)
    ref = arrays(OLD/"params.npz")
    np.testing.assert_allclose(par["deep_inv"],ref["h_precision"],atol=1e-10)
    np.testing.assert_allclose(par["deep_means"]*par["deep_sd"]+par["deep_mu"],ref["h_means"],atol=1e-10)
    np.savez(FIT/"original.npz",**par)
    fit,dev = [fit84.dataset(data[k],par) for k in ("fit","dev")]
    curves,chosen,nets = [],{},{}
    # Only redirect the output folder. The algorithm, matched random draws, seeds and optimizer are r084's.
    with patch.object(fit84,"OUT",FIT):
        for key in orig.T["variants"]:
            history,chosen[key] = fit84.train(key,fit,dev)
            curves.extend(history)
            net = orig.Velocity()
            net.load_state_dict(torch.load(FIT/(key+".pt"),map_location="cpu",weights_only=True))
            nets[key] = net.eval().double().requires_grad_(False)
    save(FIT/"original.csv",curves)
    a,b = orig.endpoints(data["fit"])
    v = b-a
    params = dict(mu=v.mean(0),sd=v.std(0,ddof=1),a_mu=a.mean(0),a_sd=a.std(0,ddof=1),
                  weight=par["weight"],bias=par["bias"])
    check(min(params["a_sd"])>0 and min(params["sd"])>0,"displacement scale")
    fit85.gaussian(params,v,data["fit"]["label"])
    # CIFAR has one observation per image ID. Train the difficulty head on 70% of development images.
    h = dict(cond.H,train_scenes_in_dev=N["difficulty_fit"])
    with patch.object(fit85,"OUT",FIT),patch.object(fit85,"H",h):
        trace,chosen["scale"] = fit85.fit_scale(data["dev"],nets,par,params)
        history,chosen["transport"] = fit85.fit_transport(data,params)
    check(chosen["scale"]["fit_n"]==N["difficulty_fit"],"scale sampling")
    save(FIT/"conditional.csv",trace+history)
    np.savez(FIT/"conditional.npz",**params)
    files = ["original.npz","conditional.npz","original.csv","conditional.csv",*[k+".pt" for k in chosen]]
    info = dict(signature=st,chosen=chosen,source=features["stats"],files={k:digest(FIT/k) for k in files})
    check(signature()==st,"fit inputs changed")
    write(FIT/"fit.json",info)
    return fitted()


if __name__=="__main__":
    rec = train()
    print("Selected by normal validation",rec["chosen"],flush=True)
    print("Fit",digest(FIT/"fit.json"))
