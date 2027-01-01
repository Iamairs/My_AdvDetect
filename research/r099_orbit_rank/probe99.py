"""Reproduce 1-, 3- and 21-position observations with the same calibrated parameters."""
import argparse

from orbit99 import (P,G,DEV,OUT,torch,np,inputs,old,archive,normal,save,check,read,digest,
                     model,previous,Orbit,measures,load_scores,paced)
from run99 import frozen
from ablate99 import DEST,check_source


class OrbitProbe(torch.nn.Module):
    """Only one input image at runtime. No class label or access to the evaluation files."""
    def __init__(self,mode="scaled",positions=3):
        super().__init__()
        if mode not in ("flow","scaled","direct") or positions not in (2,3,G):
            raise ValueError("mode or positions")
        self.mode,self.positions = mode,positions
        lock = frozen() if mode=="flow" else check_source()
        if mode=="flow":
            key = "one" if positions==2 else f"deviation_{positions}"
        else:
            key = mode+"_"+str(1 if positions==2 else positions)
        self.key = key
        self.register_buffer("threshold",model.tensor(lock["cuts"][lock["methods"].index(key)]))
        self.model = inputs.Circuit().classifier
        _,par = previous()
        if mode=="flow":
            self.field = model.Field(par).to(DEV)
            self.field.load_state_dict(torch.load(model.OUT/"field.pt",map_location=DEV,weights_only=True))
        self.register_buffer("dct",model.basis())
        self.register_buffer("mu",model.tensor(par["dct_mu"]).view(1,16,1,1))
        self.register_buffer("sd",model.tensor(par["dct_sd"]).view(1,16,1,1))
        self.register_buffer("scale",model.tensor(par["deep_sd"]))
        self.register_buffer("center",model.tensor(par["deep_means"]))
        a = par["deep_inv"].astype(float)
        self.register_buffer("factor",model.tensor(np.linalg.cholesky((a+a.T)/2)))
        rng = np.random.default_rng(P["seed"])
        speed = rng.integers(1,G,size=(2,32,32))
        self.register_buffer("speed",torch.as_tensor(speed,device=DEV))
        steps = [1] if positions==2 else ([1,G-1] if positions==3 else list(range(1,G)))
        self.register_buffer("time",torch.tensor(steps,device=DEV))
        self.eval().requires_grad_(False)

    def views(self,x):
        b = len(x)
        coeff = (model.F.conv2d(x,self.dct,stride=4)-self.mu)/self.sd
        retained,z = coeff[:,:12],coeff[:,12:]
        if self.mode=="flow":
            ctx = self.field.context(retained)
            z = self.field.encode(z,ctx)
        if self.mode=="direct":
            z = z*self.sd[:,12:]+self.mu[:,12:]
        delta = Orbit.move(self,z,self.time).flatten(0,1)

        def repeat(v):
            return v[:,None].expand(-1,self.positions-1,-1,-1,-1).flatten(0,1)
        if self.mode=="direct":
            delta = (delta-self.mu[:,12:])/self.sd[:,12:]
        if self.mode=="flow":
            delta = self.field.decode(delta,tuple(map(repeat,ctx)))
        v = torch.cat((repeat(retained),delta),1)
        img = model.F.conv_transpose2d(v*self.sd+self.mu,self.dct,stride=4)
        return torch.cat((x,img.view(b,self.positions-1,128,128).clamp(0,1)),1)

    def forward(self,x):
        """Returns original prediction, view predictions and one thresholded score."""
        if x.ndim!=4 or tuple(x.shape[1:])!=(1,128,128) or x.dtype!=torch.float32:
            raise ValueError("Expected float32 [B,1,128,128]")
        if not (torch.isfinite(x).all() and x.min()>=0 and x.max()<=1):
            raise ValueError("Expected linear amplitudes in [0,1]")
        if self.training:
            raise RuntimeError("The classifier must remain frozen")
        views = self.views(x)
        n = self.model.backbone
        def encode(block):
            stem = n.maxpool(n.relu(n.bn1(n.conv1(self.model.normalize(block)))))
            return n.avgpool(n.layer4(n.layer3(n.layer2(n.layer1(stem))))).flatten(1)
        h = torch.cat([encode(z) for z in views.flatten(0,1).unsqueeze(1).split(P["split"])]).view(
            len(x),self.positions,-1)
        logits = n.fc(h)
        y = logits.argmax(-1)
        c = self.center[y]
        d = ((h-h[:,:1])/self.scale+c[:,:1]-c) @ self.factor
        # The original two-view control used the entire difference; all other
        # controls include the original observation in the centroid.
        value = d[:,1].square().sum(-1) if self.positions==2 else d.mean(1).square().sum(-1)
        return dict(score=value,alarm=value>self.threshold,pred=y[:,0],all_pred=y,logits=logits)


def test():
    d = old.reader()
    x,_ = normal(d,"cal17",archive.inventory())
    pace = d.Pace()
    for mode in ("scaled","direct","flow"):
        for m in (2,3,G):
            net = OrbitProbe(mode,m)
            one = model.tensor(x[:1]).requires_grad_(True)
            out = net(one)
            g, = torch.autograd.grad(out["score"].sum(),one)
            check(torch.isfinite(g).all() and g.abs().max()>0,"gradient")
            with torch.no_grad():
                for b in (1,3):
                    y = net(model.tensor(x[:b]))
                    torch.testing.assert_close(y["score"][:1],out["score"],atol=.0003,rtol=.001)
                print(net.key,"cut",float(net.threshold),"first",float(y["score"][0]))


@torch.no_grad()
def replay():
    """Compare the lightweight three-input versions against all locked values."""
    d = old.reader()
    pace = d.Pace()
    parent,old_data = load_scores(OUT)
    base,short_data = load_scores(DEST)
    modes = ("scaled","flow")
    nets = {k:OrbitProbe(k,3) for k in modes}
    rows = []
    for tag,x,meta in inputs.evaluation_inputs(d):
        for mode,net in nets.items():
            lock,data = (parent,old_data) if mode=="flow" else (base,short_data)
            vals = data[tag]["values"][:,lock["methods"].index(net.key)]
            pred = data[tag]["choices" if mode=="flow" else "scaled_pred"][:,[0,1,-1]]
            batches = []
            for b in torch.from_numpy(x).split(12):
                with paced(pace):
                    batches.append(net(b.to(DEV)))
            score = torch.cat([q["score"] for q in batches]).cpu().numpy()
            answers = torch.cat([q["all_pred"] for q in batches]).cpu().numpy()
            np.testing.assert_array_equal(pred[:,0],meta["pred"])
            flips = (answers!=pred).any(1)
            err = np.abs(score-vals)
            stable = ~flips
            np.testing.assert_allclose(score[stable],vals[stable],rtol=.002,atol=.0003)
            cut = float(net.threshold)
            mismatch = (score>cut)!=(vals>cut)
            rows.append(dict(mode=mode,tag=tag,n=len(x),max_error_same_class=err[stable].max(),
                             changed_prediction=flips.sum(),changed_alarm=mismatch.sum()))
        print(tag,len(x),[r["changed_alarm"] for r in rows[-2:]])
    save(DEST/"replay.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["test","replay"])
    {"test":test,"replay":replay}[parser.parse_args().mode]()
