"""Small single-image probe. No additional learned network at inference time."""
from field98 import basis, turn, F, torch, np, DEV, tensor, inputs, normal, old, archive, paced
from run98 import frozen
from ablate98 import files, DEST
from field98 import read, digest, check


def check_source():
    lock = read(DEST/"lock.json")
    check(lock["code"] == files() and digest(DEST/"source.npz") == lock["sha"],"calibration")
    with np.load(DEST/"source.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(np.sort(f["values"],axis=0)[389],lock["cuts"])
    return lock


class DirectEndpoints(torch.nn.Module):
    """Frozen original classifier and fixed normal statistics. Output columns are independent."""
    def __init__(self):
        super().__init__()
        parent,par = frozen()
        cross = check_source()
        self.model = inputs.Circuit().classifier
        self.register_buffer("dct",basis())
        self.register_buffer("angle",tensor(np.deg2rad(parent["raw_angle"])))
        self.register_buffer("scale",tensor(par["deep_sd"]))
        self.register_buffer("means",tensor(par["deep_means"]))
        covinv = par["deep_inv"].astype(float)
        self.register_buffer("factor",tensor(np.linalg.cholesky(.5*(covinv+covinv.T))))
        cols = [cross["methods"].index(k) for k in ("raw_end","raw_end_class")]
        self.register_buffer("cuts",tensor([cross["cuts"][i] for i in cols]))
        self.eval().requires_grad_(False)

    def views(self,x):
        coeff = F.conv2d(x,self.dct,stride=4)
        def apply(sign):
            details = turn(coeff[:,12:],sign*self.angle)
            both = torch.cat((coeff[:,:12],details),1)
            return F.conv_transpose2d(both,self.dct,stride=4).clamp(0,1)
        return torch.stack([x,apply(1),apply(-1)],1)

    def forward(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(1,128,128) or x.dtype!=torch.float32:
            raise ValueError("Expected B x 1 x 128 x 128 float32")
        if not (torch.isfinite(x).all() and x.min()>=0 and x.max()<=1):
            raise ValueError("Expected finite linear amplitudes in [0,1]")
        if self.training:
            raise RuntimeError("Use eval mode")
        y = self.model.normalize(self.views(x).flatten(0,1))
        net = self.model.backbone
        y = net.maxpool(net.relu(net.bn1(net.conv1(y))))
        h = net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(y))))).reshape(len(x),3,-1)
        logits = net.fc(h)
        pred = logits.argmax(2)
        means = self.means[pred]
        delta = ((h[:,1:]-h[:,:1])/self.scale).mean(1)
        relative = delta+means[:,0]-means[:,1:].mean(1)
        scores = (torch.stack((delta,relative),1)@self.factor).square().sum(2)
        return dict(predictions=pred,logits=logits,scores=scores,alarms=scores>self.cuts)


def selftest():
    detector = DirectEndpoints()
    lock = check_source()
    cols = [lock["methods"].index(k) for k in ("raw_end","raw_end_class")]
    d = old.reader()
    x,_ = normal(d,"cal17",archive.inventory())
    pace = d.Pace()
    with np.load(DEST/"source.npz",allow_pickle=False) as f:
        reference = f["values"][:,cols]
        labels = f["choices"][:,[0,12,16]]
    with torch.no_grad():
        parts = []
        for b in torch.from_numpy(x).split(12):
            with paced(pace):
                parts.append(detector(b.to(DEV)))
        values = torch.cat([b["scores"] for b in parts]).cpu().numpy()
        pred = torch.cat([b["predictions"] for b in parts]).cpu().numpy()
        np.testing.assert_array_equal(pred,labels)
        np.testing.assert_allclose(values,reference,rtol=.001,atol=.0002)
        near = np.abs(values-detector.cuts.cpu().numpy()).min(1)
        changed = ((reference>detector.cuts.cpu().numpy())!=(values>detector.cuts.cpu().numpy())).any(1)
        assert np.all(near[changed]<.0002)
        one = detector(tensor(x[:1]))["scores"]
        np.testing.assert_allclose(one.cpu().numpy(),reference[:1],rtol=.001,atol=.0002)
    sample = tensor(x[:1]).requires_grad_(True)
    out = detector(sample)
    for j in range(2):
        g, = torch.autograd.grad(out["scores"][0,j],sample,retain_graph=(j==0))
        assert torch.isfinite(g).all() and g.abs().sum()>0
    print("checked",len(x),"maximum error",np.abs(values-reference).max(),"threshold ties affected",
          changed.sum(),"cuts",detector.cuts.tolist())


if __name__ == "__main__":
    selftest()
