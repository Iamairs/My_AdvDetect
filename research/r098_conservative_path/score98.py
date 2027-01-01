"""Evaluate the locked joint density model. Class centers cancel for all primary scores."""
from field98 import (P, N, OUT, DEV, torch, np, inputs, tensor, check, validate, paced,
                     Field, turn)


class Detector:
    def __init__(self, par):
        self.net = inputs.Circuit()
        self.field = Field(par).to(DEV).eval().requires_grad_(False)
        self.field.load_state_dict(torch.load(OUT/"field.pt", map_location=DEV, weights_only=True))
        self.stat = {k: tensor(v) for k, v in par.items()}
        for key in ("signed", "deep"):
            a = par[key+"_inv"].astype(float)
            self.stat[key+"_factor"] = tensor(np.linalg.cholesky((a+a.T)*.5))
        t = torch.arange(1, N+1, device=DEV)/N
        self.times = torch.cat((t, -t)).view(1, -1, 1, 1, 1)
        self.order = torch.tensor([0]+P["permutation"], device=DEV)

    def md(self, h, choice, key):
        par = self.stat
        residual = (h-par[key+"_mu"])/par[key+"_sd"] - par[key+"_means"][choice]
        return (residual @ par[key+"_factor"]).square().sum(-1)


    def start(self,x):
        coeff = self.field.decompose(x)
        s,d = coeff[:,:12],coeff[:,12:]
        ctx = self.field.context(s)
        z = self.field.encode(d,ctx)
        return s,d,z,ctx

    def views(self,initial,angle,kind="flow"):
        s,d,z,ctx = initial
        # Use the same sine and cosine for all conjugated paths at a given time.
        if kind == "linear":
            z = (d-ctx[1])/ctx[2]
        elif kind == "raw":
            z = d*self.field.sd[:,12:]+self.field.mu[:,12:]
        n,m = len(d),2*N
        t = (self.times*np.deg2rad(float(angle))).expand(n,-1,-1,-1,-1).flatten(0,1)

        def repeat(a):
            return a[:,None].expand(-1,m,-1,-1,-1).flatten(0,1)

        rotated = turn(repeat(z),t)
        if kind == "flow":
            moving = self.field.decode(rotated,tuple(map(repeat,ctx)))
        elif kind == "linear":
            moving = rotated*repeat(ctx[2])+repeat(ctx[1])
        else:
            moving = (rotated-self.field.mu[:,12:])/self.field.sd[:,12:]
        return self.field.compose(torch.cat((repeat(s),moving),1)).reshape(n,m,128,128)

    def measure(self, x):
        h, signed = self.net.path(self.net.stem(x.flatten(0,1).unsqueeze(1)), "full")
        h = h.unflatten(0, x.shape[:2])
        y = self.net.net.fc(h).argmax(-1)
        return h, signed.unflatten(0, x.shape[:2])[:,0], y

    def whiten(self, h):
        return ((h[:,1:]-h[:,:1])/self.stat["deep_sd"]) @ self.stat["deep_factor"]


    @torch.inference_mode()
    def determine(self,x,pace):
        records = []
        for angle in P["angles"]:
            terms = []
            for xb in torch.from_numpy(x).split(P["batch"]):
                with paced(pace):
                    xb = xb.to(DEV)
                    start = self.start(xb)
                    raw = self.views(start,angle)
                    pred = self.measure(torch.cat((xb,raw.clamp(0,1)),1))[2]
                    match = (pred[:,1:] == pred[:,:1]).float()
                    actual = (raw[:,[N-1,-1]].clamp(0,1)-xb).square().mean((1,2,3)).sqrt()*255
                    cost = (raw[:,[N-1,-1]]-xb).square().mean((1,2,3))
                    observed_power = ((start[1]*self.field.sd[:,12:]+self.field.mu[:,12:])**2).sum(1)
                    energy = observed_power.mean((1,2))/16
                    terms.append(torch.cat((match,actual[:,None],cost[:,None],energy[:,None]),1).cpu().numpy())
            merged = np.concatenate(terms).astype(float)
            agree = merged[:,:2*N].mean(0)
            rms = float(np.median(merged[:,-3]))
            ratio = merged[:,-2].mean()/(2*merged[:,-1].mean())
            print("angle",angle,"dev",np.round(agree,4),"rms",rms,"1-cos",ratio)
            records.append(dict(angle=angle, agreement=agree.tolist(),rms=rms,ratio=float(ratio)))
            if min(agree) >= P["min_agree"] and rms >= P["min_rms255"] and 0 < ratio <= 1:
                return angle,float(np.rad2deg(np.arccos(1-ratio))),records
        raise ValueError("No stable normal range")

    @torch.inference_mode()
    def batch(self,x,angle,raw_angle):
        def norm(z):
            return z.square().sum(-1)

        init = self.start(x)
        raw = self.views(init,angle)
        direct = self.views(init,raw_angle,"raw")
        linear = self.views(init,angle,"linear")
        mid = .5*(raw[:,N-1:N]+raw[:,2*N-1:2*N])
        h,s,pred = self.measure(torch.cat((x,raw,direct,linear,mid),1).clamp(0,1))
        diff = self.whiten(h)
        views = diff[:,:2*N]
        start = pred[:,0]
        scores = dict(md_signed=self.md(s,start,"signed"), md_deep=self.md(h[:,0],start,"deep"),
                      nll=self.field.energy(init[2],init[3]))
        pairs = views.unflatten(1, (2,N))
        average = pairs.mean(1)
        for i in range(1,N+1):
            scores["mean_"+str(i)] = norm(average[:,:i].mean(1))
            scores["positive_"+str(i)] = norm(pairs[:,0,i-1])
            scores["end_"+str(i)] = norm(average[:,i-1])
        scores["lengths"] = norm(views).mean(1)
        scores["raw_rotation"] = norm(diff[:,2*N:4*N].mean(1))
        scores["midpoint"] = norm(diff[:,-1])
        centers = self.stat["deep_means"][pred[:,:1+2*N]]
        change = (centers[:,0]-centers[:,1:].mean(1)) @ self.stat["deep_factor"]
        scores["variable_center"] = norm(views.mean(1)+change)
        # Permuting the four pairs has no effect on their vector average.
        shuffled = average.index_select(1,self.order[1:]-1)
        scores["permuted_mean"] = norm(shuffled.mean(1))
        full = torch.cat((torch.zeros_like(pairs[:,:,:1]),pairs),2)
        for key, traj in (("path",full),("unordered",full.index_select(2,self.order))):
            scores[key] = norm(traj.diff(dim=2)).sqrt().sum(-1).mean(1)

        scores["linear"] = norm(diff[:,4*N:6*N].mean(1))
        scores["second_segment"] = norm(average[:,N//2:].mean(1)-average[:,N//2-1])
        # Whitening with the center derived from the prediction at each observation.
        for i in range(1,N+1):
            c = (centers[:,1:].unflatten(1,(2,N))[:,:,:i]).mean((1,2))
            offset = (centers[:,0]-c) @ self.stat["deep_factor"]
            scores["center_"+str(i)] = norm(average[:,:i].mean(1)+offset)
        scores["end_center"] = norm(average[:,-1]+
            (centers[:,0]-.5*(centers[:,N]+centers[:,-1]))@self.stat["deep_factor"])
        scores["switch"] = (pred[:,1:1+2*N] != start[:,None]).float().mean(1)
        top = self.net.net.fc(h[:,0]).topk(2,dim=1).values
        scores["low_margin"] = top[:,1]-top[:,0]
        scores["nll_after"] = self.field(self.field.decompose(raw[:,N-1:N].clamp(0,1)))
        scores["raw_rms"] = (direct[:,N-1]-x[:,0]).square().mean((1,2)).sqrt()*255
        scores["rms"] = (raw[:,N-1]-x[:,0]).square().mean((1,2)).sqrt()*255
        scores["changed_fraction"] = ((raw<0)|(raw>1)).float().mean((1,2,3))
        scores["clipping"] = (raw-raw.clamp(0,1)).square().mean((1,2,3))*255**2
        scores["rms_actual"] = ((raw[:,N-1].clamp(0,1)-x[:,0]).square().mean((-1,-2))).sqrt()*255
        byte = (x*255).round()/255
        bh, _, by = self.measure(torch.cat((byte,self.views(self.start(byte),angle)),1).clamp(0,1))
        scores["as_byte"] = norm(self.whiten(bh).mean(1))
        return (list(scores), torch.stack(list(scores.values()),1).cpu().numpy(),
                pred.cpu().numpy(), by[:,0].cpu().numpy())

    def run(self, images, pace, angle, raw_angle, batch=None):
        validate(images)
        records = []
        for x in torch.from_numpy(images).split(batch or P["batch"]):
            with paced(pace):
                records.append(self.batch(x.to(DEV),angle,raw_angle))
        keys = records[0][0]
        check(all(row[0] == keys for row in records), "methods")
        result = dict(zip(("values","choices","byte_pred"),
                          (np.concatenate(v) for v in list(zip(*records))[1:]), strict=True))
        values = result["values"]
        check(np.isfinite(values).all(), "nonfinite score")
        np.testing.assert_allclose(values[:,keys.index("mean_"+str(N))],
                                   values[:,keys.index("permuted_mean")],rtol=1.e-5)
        return keys, result
