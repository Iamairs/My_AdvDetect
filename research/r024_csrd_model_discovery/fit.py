"""Setup and score a frozen classifier without a named feature-layer list."""
from dataclasses import dataclass

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from run import CertifiedSimplexQP, capture,deploy,discover,normal_references,pack,qp_score,unique_representations


@dataclass
class FittedDetector:
    model: torch.nn.Module
    points: tuple
    transforms: tuple
    bank: np.ndarray
    width: int
    cfg: dict
    transform: object
    device: torch.device
    threshold: float | None = None

    def score(self, batches):
        logits,x = capture(self.model,self.points,batches,self.device)
        p = np.argmax(logits,axis=1)
        q = [self.transform(a,b).numpy() for a,b in zip(x,self.transforms,strict=True)]
        z = pack(q,self.width,tuple(range(len(self.points))))
        with threadpool_limits(limits=2):
            score,_ = qp_score(self.bank,z,p,self.cfg,CertifiedSimplexQP)
        return p,score

    def predict(self,batches):
        if self.threshold is None:
            raise RuntimeError('The detector has not been calibrated')
        pred,score = self.score(batches)
        return pred,score,score>self.threshold


def fit_detector(model,example,nclasses,reference,reference_labels,selection,selection_labels,
                 selection_scenes,calibration,cfg,device):
    """Fit from normal data. Input iterables supply tensors only, in label order."""
    from research.r002_shared_reference.detector import choose_medoids,fit_transform,transform

    model = model.to(device).eval()
    points = discover(model,example.to(device),nclasses)
    _,raw_train = capture(model,points,reference,device)
    keep,aliases = unique_representations(points,raw_train)
    points,raw_train = [points[i] for i in keep],[raw_train[i] for i in keep]
    logits,raw_select = capture(model,points,selection,device)
    width, = cfg['candidate_widths']
    with threadpool_limits(limits=2):
        transforms = [fit_transform(x,width) for x in raw_train]
        train,select = [[transform(x,t).numpy() for x,t in zip(data,transforms,strict=True)]
                        for data in (raw_train,raw_select)]
        refs=normal_references(train,np.asarray(reference_labels),cfg,choose_medoids)
        normal,_,_,gap=deploy(train,select,refs,np.asarray(selection_labels),logits,np.asarray(selection_scenes),None,cfg)
    ids = tuple(normal[width]['selected'])
    bank = pack([x[refs] for x in train],width,ids)
    detector = FittedDetector(model,tuple(points[i] for i in ids),tuple(transforms[i] for i in ids),
                              bank,width,cfg,transform,device)
    _,calibration_scores = detector.score(calibration)
    n=len(calibration_scores)
    rank=int(np.ceil((n+1)*(1-cfg['target_fpr'])))
    detector.threshold=float(np.sort(calibration_scores)[rank-1]) if rank<=n else float('inf')
    return detector,dict(choices=normal[width],candidates=[p.path for p in points],duplicates=aliases,
                         selected_paths=[p.path for p in detector.points],calibration_n=n,normal_max_gap=gap)
