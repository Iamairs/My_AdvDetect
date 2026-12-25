"""How is class-conditional distance distributed across semantic and nuisance directions?"""
import numpy as np
from threadpoolctl import threadpool_limits
from base049 import Q, OUT, P, TAGS, config, data, require, compare, save
from path048 import file, SOURCE
from geometry048 import gaussian, covariance, centered
from scipy.linalg import eigh, orth

S = config("spectrum.yaml")


def get(tag, keys):
    path = file(tag, "pilot")
    m = data.read(path.with_suffix(".json"))
    require(m["source"] == SOURCE and m["tag"] == tag and m["mode"] == "pilot", tag)
    with np.load(data.checked(path,m["sha256"]), allow_pickle=False) as f:
        return {k:f[k] for k in keys}


def pilot_data(layers, extra=()):
    keys = [*layers, "pred", "logits", "label", *extra]
    fit = get("fit", keys)
    items = {t:get(t,[*keys,"ids","fold","success"]) for t in ["normal",*TAGS]}
    require(all(np.all(a["fold"] == Q["reference_fold"]) for a in items.values()), "pilot")
    join = {k:np.concatenate([a[k] for a in items.values()]) for k in keys}
    return fit, items, join, slice(len(items["normal"]["pred"]))


def screen(items, scores, name):
    start = 0
    remain = {}
    for tag, a in items.items():
        end = start+len(a["pred"])
        remain[tag] = {**{k:x for k,x in a.items() if x.ndim==1},
                       **{k:x[start:end] for k,x in scores.items()}}
        start = end
    return compare(remain,list(scores),name)


def basis(x,y):
    g = gaussian(x,y)
    centers, cov = covariance(centered(x,g), y)
    eigen, axes = eigh(cov)
    eigen, axes = eigen[::-1]-P["ridge"], axes[:,::-1]
    require(eigen.min()>-1e-9,"eigenvalues")
    w = axes/np.sqrt(eigen+S["subspace_ridge"])
    mu = centers @ w
    span = orth(mu.T)
    require(span.shape[1] == len(centers)-1, "center rank")
    unit = mu/np.linalg.norm(mu,axis=1,keepdims=True)
    rand, _ = np.linalg.qr(np.random.default_rng(S["random_seed"]).normal(size=span.shape))
    return dict(g=g, axes=axes, eigen=eigen, span=span, unit=unit, rand=rand)


def small_md(x, ref):
    z = x[ref]
    u, s = z.mean(0), np.maximum(z.std(0,ddof=1),S["null"])
    a = (x-u)/s
    cov = a[ref].T @ a[ref]/(len(z)-1) + S["small_ridge"]*np.eye(a.shape[1])
    return ((a @ np.linalg.inv(cov))*a).sum(1)


def log(x):
    return np.log(np.maximum(x,S["null"]))


def breakdown(x,c,model,ref):
    g = model["g"]
    r = centered(x,g)-g["means"][c]
    p = r @ model["axes"]
    eig = model["eigen"]
    h = p/np.sqrt(eig+S["subspace_ridge"])
    power = h**2
    radius = power.sum(1)
    out = {"distance":radius, "euclidean":(p**2).sum(1)}
    for k in S["regularization"]:
        out["ridge_"+str(k)] = (p**2) @ (1/(eig+k))
    for m in S["groups"]:
        a = log(power.reshape(len(p),m,-1).sum(2))
        out["spectrum_"+str(m)] = small_md(a,ref)
        out["shape_"+str(m)] = small_md(a-a.mean(1,keepdims=True),ref)
    along = (h*model["unit"][c]).sum(1)
    sub = np.sum((h @ model["span"])**2,axis=1)
    rest, other = radius-sub, sub-along**2
    require(min(other.min(),rest.min()) > -1e-6, "orthogonal split")
    random = np.sum((h @ model["rand"])**2,axis=1)
    out.update(inward=-along, magnitude=abs(along), competing=other, outside=rest,
               semantic=sub, class_fraction=sub/radius,
               class_shape=small_md(np.column_stack([along,log(other),log(rest)]),ref),
               class_unsigned=small_md(np.column_stack([log(sub),log(rest)]),ref),
               random=small_md(np.column_stack([log(random),log(radius-random)]),ref),
               class_scale_free=small_md(np.column_stack([along/np.sqrt(radius),log(other/disp(rest))]),ref),
               total=small_md(log(radius[:,None]),ref))
    return out


def disp(x):
    return np.maximum(x,S["null"])


def run():
    fit, items, join, ref = pilot_data(S["layers"])
    scores = {}
    for k in S["layers"]:
        g = basis(fit[k],fit["label"])
        result = breakdown(join[k],join["pred"],g,ref)
        scores.update({k+"_"+m:v for m,v in result.items()})
    a = screen(items,scores,"pilot_spectrum")
    print((100*a.head(13)).round(2).to_string())
    print((100*a.loc[S["primary"]]).round(2).to_string())


if __name__ == "__main__":
    with threadpool_limits(Q["threads"]):
        run()
