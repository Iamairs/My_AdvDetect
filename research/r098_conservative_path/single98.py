"""Minimal three-view measurement for one MSTAR image, without any reference image."""
from field98 import torch, np, DEV, tensor, inputs, turn, Field, OUT, old, normal, archive, paced
from run98 import frozen


class Endpoints(torch.nn.Module):
    """Run one original and two endpoints, exposing both locked readouts and calibration lines."""
    def __init__(self):
        super().__init__()
        lock, par = frozen()
        self.field = Field(par).to(DEV)
        self.field.load_state_dict(torch.load(OUT/"field.pt",weights_only=True,map_location=DEV))
        self.model = inputs.Circuit().classifier
        self.register_buffer("theta",tensor(np.deg2rad(lock["angle"])))
        self.register_buffer("scale",tensor(par["deep_sd"]))
        self.register_buffer("means",tensor(par["deep_means"]))
        inv = par["deep_inv"].astype(float)
        self.register_buffer("factor",tensor(np.linalg.cholesky((inv+inv.T)/2)))
        self.register_buffer("cuts",tensor([lock["cuts"][lock["methods"].index(k)] for k in
                                            ("end_4","end_center")]))
        self.eval().requires_grad_(False)

    def vary(self,x):
        c = self.field.decompose(x)
        kept,d = c[:,:12],c[:,12:]
        ctx = self.field.context(kept)
        z = self.field.encode(d,ctx)
        def view(t):
            other = self.field.decode(turn(z,t),ctx)
            return self.field.compose(torch.cat((kept,other),1)).clamp(0.,1.)
        return torch.stack((x,view(self.theta),view(-self.theta)),1)

    def forward(self,x):
        """x is a B x 1 x 128 x 128 float32 tensor of linear amplitudes in [0,1]."""
        if x.ndim!=4 or tuple(x.shape[1:])!=(1,128,128) or x.dtype!=torch.float32:
            raise ValueError("Expected B x 1 x 128 x 128 single-channel float32")
        if not (torch.isfinite(x).all() and x.min()>=0 and x.max()<=1):
            raise ValueError("Input must be finite and in [0,1]")
        if self.training:
            raise RuntimeError("Use evaluation mode")
        y = self.model.normalize(self.vary(x).flatten(0,1))
        net = self.model.backbone
        y = net.maxpool(net.relu(net.bn1(net.conv1(y))))
        h = net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(y))))).reshape(len(x),3,-1)
        logits = net.fc(h)
        pred = logits.argmax(2)
        c = self.means[pred]
        delta = ((h[:,1:]-h[:,:1])/self.scale).mean(1)
        relative = delta + c[:,0] - c[:,1:].mean(1)
        # The class-independent branch has a continuous gradient path. The center index
        # in the other branch is discrete. No robustness certificate is inferred.
        score = (torch.stack([delta,relative],1)@self.factor).square().sum(2)
        return {"predictions":pred,"logits":logits,"scores":score,"alarms":score>self.cuts}


def selftest():
    detector = Endpoints()
    lock, _ = frozen()
    ids = [lock["methods"].index(k) for k in ("end_4","end_center")]
    d = old.reader()
    x,_ = normal(d,"dev",archive.inventory())
    pace = d.Pace()
    with np.load(OUT/"source.npz",allow_pickle=False) as f:
        reference = f["dev"][:,ids]
        expected = f["dev_choices"][:,[0,4,8]]
    with torch.no_grad():
        pieces = []
        for b in torch.from_numpy(x).split(16):
            with paced(pace):
                pieces.append(detector(b.to(DEV)))
        values = torch.cat([b["scores"] for b in pieces]).cpu().numpy()
        pred = torch.cat([b["predictions"] for b in pieces]).cpu().numpy()
        np.testing.assert_array_equal(pred,expected)
        np.testing.assert_allclose(values,reference,rtol=1.e-3,atol=2.e-4)
        np.testing.assert_array_equal(values>detector.cuts.cpu().numpy(),reference>detector.cuts.cpu().numpy())
        one = detector(tensor(x[:1]))["scores"]
        np.testing.assert_allclose(one.cpu().numpy(),reference[:1],rtol=1.e-3,atol=2.e-4)
    sample = tensor(x[:1]).requires_grad_(True)
    result = detector(sample)
    for j in range(2):
        g, = torch.autograd.grad(result["scores"][0,j],sample,retain_graph=(j==0))
        assert torch.isfinite(g).all() and g.abs().sum()>0
    print(len(x),"scores match",np.abs(values-reference).max(),"thresholds",detector.cuts.tolist())


if __name__ == "__main__":
    selftest()
