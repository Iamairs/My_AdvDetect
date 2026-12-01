"""类别对比的有符号多层CAM统计；启发性改造，非ML-SAFE逐项复现。"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from research.mechanisms.common import StageBackbone, fit_profile, distance_profile


FEATURE_NAMES = ['log_rms','signed_mean','relative_std','skew','kurtosis','tv_x','tv_y',
                 'absolute_entropy','positive_energy','quadrant_00','quadrant_01','quadrant_10','quadrant_11']


def map_statistics(value, epsilon=1e-6):
    """13个平滑/分段可微量；没有灰度取整、直方图桶索引或detach。"""
    flat=value.flatten(1)
    rms=(flat.square().mean(1)+epsilon**2).sqrt()
    normalized=value/rms[:,None,None]
    nf=normalized.flatten(1);mean=nf.mean(1);center=nf-mean[:,None]
    variance=center.square().mean(1)+epsilon**2
    std=variance.sqrt()
    magnitude=(nf.square()+epsilon**2).sqrt()
    probability=magnitude/magnitude.sum(1,keepdim=True)
    entropy=-(probability*probability.log()).sum(1)/math.log(nf.shape[1])
    dx=((normalized[:,:,1:]-normalized[:,:,:-1]).square()+epsilon**2).sqrt().mean((1,2))
    dy=((normalized[:,1:,:]-normalized[:,:-1,:]).square()+epsilon**2).sqrt().mean((1,2))
    positive=F.relu(nf).square().sum(1)/(nf.square().sum(1)+epsilon)
    quadrants=F.adaptive_avg_pool2d(normalized[:,None],2).flatten(1)
    summary=torch.stack([torch.log(rms+epsilon),mean,std,center.pow(3).mean(1)/std.pow(3),
        center.pow(4).mean(1)/variance.square(),dx,dy,entropy,positive],1)
    return torch.cat([summary,quadrants],1)


class SaliencyEvidenceDetector(nn.Module):
    modes=('amp','pattern','full','normal_joint','normal_max')

    def __init__(self,model,config):
        super().__init__()
        self.model=model.eval().requires_grad_(False)
        self.view=StageBackbone(model)
        self.cfg=config
        dimension=len(config['stages'])*len(FEATURE_NAMES)
        amp=torch.arange(0,dimension,len(FEATURE_NAMES))
        pattern=torch.tensor([i for i in range(dimension) if i not in amp.tolist()])
        self.register_buffer('amp_indices',amp)
        self.register_buffer('pattern_indices',pattern)
        self.register_buffer('feature_mean',torch.zeros(dimension))
        self.register_buffer('feature_std',torch.ones(dimension))
        self.register_buffer('profile_mean',torch.zeros(config['num_classes'],dimension))
        self.register_buffer('profile_precision',torch.eye(dimension).expand(config['num_classes'],-1,-1).clone())
        width=config['hidden_dim']
        self.heads=nn.ModuleDict({name:nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Linear(width,1))
            for name,d in [('amp',len(amp)),('pattern',len(pattern)),('full',dimension)]})
        self.heads.requires_grad_(False)
        self.fitted=False

    def features(self,images,classes=None,track_input=False):
        # Inference still needs a first derivative to construct CAM. Adaptive scoring
        # explicitly builds the derivative graph; no inference optimization is reused there.
        with torch.enable_grad():
            x=images if images.requires_grad else images.detach().requires_grad_(True)
            logits,maps=self.view.forward(x)
            classes=logits.argmax(1) if classes is None else classes
            chosen=logits.gather(1,classes[:,None]).squeeze(1)
            others=logits.masked_fill(F.one_hot(classes,logits.shape[1]).bool(),-torch.inf)
            objective=chosen-torch.logsumexp(others,1)
            selected=[maps[s-1] for s in self.cfg['stages']]
            gradients=torch.autograd.grad(objective.sum(),selected,create_graph=track_input,retain_graph=track_input)
            features=[]
            for activation,gradient in zip(selected,gradients):
                weights=gradient.mean((2,3),keepdim=True)
                evidence=(weights*activation).sum(1)
                features.append(map_statistics(evidence,self.cfg['epsilon']))
            value=torch.cat(features,1)
        if not track_input:return logits.detach(),value.detach()
        return logits,value

    def normalized(self,value):
        return (value-self.feature_mean)/self.feature_std

    @torch.no_grad()
    def fit_normal(self,features,predictions,labels):
        features=features.detach().cpu();predictions=predictions.cpu();labels=labels.cpu()
        correct=predictions.eq(labels)
        self.feature_mean.copy_(features[correct].mean(0))
        self.feature_std.copy_(features[correct].std(0,unbiased=False).clamp_min(self.cfg['std_floor']))
        z=(features-self.feature_mean.cpu())/self.feature_std.cpu()
        profile=fit_profile(z,predictions,labels,self.cfg['num_classes'],self.cfg['covariance_beta'],self.cfg['covariance_ridge'])
        self.profile_mean.copy_(profile['mean'])
        self.profile_precision.copy_(profile['precision'])
        self.fitted=True
        return {'counts':profile['counts'],'covariance_fallback':profile['fallback']}

    def score_features(self,value,classes,mode):
        if not self.fitted:raise RuntimeError('Normal feature scales are not fitted')
        z=self.normalized(value)
        if mode in self.heads:
            indices={'amp':self.amp_indices,'pattern':self.pattern_indices}.get(mode)
            if indices is not None:z=z[:,indices]
            return self.heads[mode](z).squeeze(1)
        delta=z-self.profile_mean[classes]
        if mode=='normal_joint':
            return torch.einsum('bi,bij,bj->b',delta,self.profile_precision[classes],delta)/z.shape[1]
        if mode=='normal_max':
            # Marginal variances are inferred from the covariance, not reciprocal
            # precision diagonals (which would be conditional variances).
            covariance=torch.linalg.inv(self.profile_precision)
            variance=covariance.diagonal(dim1=-2,dim2=-1)[classes].clamp_min(self.cfg['covariance_ridge'])
            return (delta.square()/variance).reshape(len(z),len(self.cfg['stages']),-1).mean(2).amax(1)
        raise ValueError(mode)

    def score(self,images,classes=None,mode='full'):
        track=torch.is_grad_enabled() and images.requires_grad
        logits,value=self.features(images,classes,track_input=track)
        classes=logits.argmax(1) if classes is None else classes
        return self.score_features(value,classes,mode)

    def state(self):
        return {'config':self.cfg,'fitted':self.fitted,
                'parameters':{k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith('model.')}}

    def restore(self,state):
        if state['config']!=self.cfg:raise ValueError('Saliency method configuration mismatch')
        expected={k for k in self.state_dict() if not k.startswith('model.')}
        if set(state['parameters'])!=expected:raise ValueError('Saliency state keys mismatch')
        self.load_state_dict(state['parameters'],strict=False)
        self.fitted=state['fitted'];self.heads.eval().requires_grad_(False)
