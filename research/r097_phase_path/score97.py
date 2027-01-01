"""Evaluate the locked frequency field. Class centers cancel for all primary scores."""
from phase97 import (P, N, DEV, torch, np, inputs, tensor, check, validate, paced,
                     spectrum, transform, features)


class Detector:
    def __init__(self, par):
        self.net = inputs.Circuit()
        self.stat = {k: tensor(v) for k, v in par.items()}
        for key in ("signed", "deep"):
            a = par[key+"_inv"].astype(float)
            self.stat[key+"_factor"] = tensor(np.linalg.cholesky((a+a.T)*.5))
        t = torch.arange(1, N+1, device=DEV)/N
        self.times = torch.cat((t, -t)).view(1, -1, 1, 1)
        self.order = torch.tensor([0]+P["permutation"], device=DEV)

    def md(self, h, choice, key):
        par = self.stat
        residual = (h-par[key+"_mu"])/par[key+"_sd"] - par[key+"_means"][choice]
        return (residual @ par[key+"_factor"]).square().sum(-1)

    def path(self, x, rate):
        return transform(spectrum(x), self.times*rate)

    def measure(self, x):
        h, signed = features(self.net, x.flatten(0, 1).unsqueeze(1))
        h = h.unflatten(0, x.shape[:2])
        y = self.net.net.fc(h).argmax(-1)
        return h, signed.unflatten(0, x.shape[:2])[:,0], y

    def whiten(self, h):
        return ((h[:,1:]-h[:,:1])/self.stat["deep_sd"]) @ self.stat["deep_factor"]

    @torch.inference_mode()
    def batch(self, x):
        def norm(z):
            return z.square().sum(-1)

        raw = self.path(x, self.stat["omega"])
        fixed = self.path(x, self.stat["fixed"])
        cosine = .5*(raw[:,N-1:N] + raw[:,2*N-1:2*N])
        h, s, pred = self.measure(torch.cat([x, raw, fixed, cosine], 1).clamp(0,1))
        diff = self.whiten(h)
        views = diff[:,:2*N]
        start = pred[:,0]
        scores = dict(md_signed=self.md(s,start,"signed"), md_deep=self.md(h[:,0],start,"deep"))
        pairs = views.unflatten(1, (2,N))
        average = pairs.mean(1)
        for i in range(1,N+1):
            scores["mean_"+str(i)] = norm(average[:,:i].mean(1))
            scores["positive_"+str(i)] = norm(pairs[:,0,i-1])
            scores["end_"+str(i)] = norm(average[:,i-1])
        scores["lengths"] = norm(views).mean(1)
        scores["fixed_mean"] = norm(diff[:,2*N:4*N].mean(1))
        scores["cosine"] = norm(diff[:,-1])
        centers = self.stat["deep_means"][pred[:,:1+2*N]]
        change = (centers[:,0]-centers[:,1:].mean(1)) @ self.stat["deep_factor"]
        scores["variable_center"] = norm(views.mean(1)+change)
        # Permuting the four pairs has no effect on their vector average.
        shuffled = average.index_select(1,self.order[1:]-1)
        scores["permuted_mean"] = norm(shuffled.mean(1))
        full = torch.cat((torch.zeros_like(pairs[:,:,:1]),pairs),2)
        for key, traj in (("path",full),("unordered",full.index_select(2,self.order))):
            scores[key] = norm(traj.diff(dim=2)).sqrt().sum(-1).mean(1)

        delta = raw[:,N-1] - x[:,0]
        scores["power"] = delta.square().mean((-1,-2))*255**2
        scores["clipping"] = (raw-raw.clamp(0,1)).square().mean((1,2,3))*255**2
        scores["rms_actual"] = ((raw[:,N-1].clamp(0,1)-x[:,0]).square().mean((-1,-2))).sqrt()*255
        byte = (x*255).round()/255
        bh, _, by = self.measure(torch.cat((byte,self.path(byte,self.stat["omega"])),1).clamp(0,1))
        scores["as_byte"] = norm(self.whiten(bh).mean(1))
        return (list(scores), torch.stack(list(scores.values()),1).cpu().numpy(),
                pred.cpu().numpy(), by[:,0].cpu().numpy())

    def run(self, images, pace, batch=None):
        validate(images)
        records = []
        for x in torch.from_numpy(images).split(batch or P["batch"]):
            with paced(pace):
                records.append(self.batch(x.to(DEV)))
        keys = records[0][0]
        check(all(row[0] == keys for row in records), "methods")
        result = dict(zip(("values","choices","byte_pred"),
                          (np.concatenate(v) for v in list(zip(*records))[1:]), strict=True))
        values = result["values"]
        check(np.isfinite(values).all(), "nonfinite score")
        np.testing.assert_allclose(values[:,keys.index("mean_"+str(N))],
                                   values[:,keys.index("permuted_mean")],rtol=1.e-5)
        return keys, result
