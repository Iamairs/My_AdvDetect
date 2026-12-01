"""鲁棒参照空间的类条件支持：MD/RMD为已知方法的受控适配，不宣称原创。"""
import torch
from torch import nn
import torch.nn.functional as F
from research.r008_robust_anchor.detector import class_margin


class RobustFeatureSupport(nn.Module):
    modes=('anchor_margin','distance','relative','class_gap','fusion_relative')
    def __init__(self,model,anchor,classes=10,feature_module='linear',shrinkage=.1):
        super().__init__();self.model=model.eval().requires_grad_(False);self.anchor=anchor.eval().requires_grad_(False)
        self.classes=classes;self.feature_module=feature_module;self.shrinkage=shrinkage
        d=anchor.get_submodule(feature_module).in_features
        self.register_buffer('centers',torch.zeros(classes,d));self.register_buffer('precision',torch.eye(d))
        self.register_buffer('background_mean',torch.zeros(d));self.register_buffer('background_precision',torch.eye(d))
        self.register_buffer('component_mean',torch.zeros(4));self.register_buffer('component_std',torch.ones(4))

    def anchor_features(self,images):
        holder=[]
        def capture(module,args):holder.append(args[0])
        handle=self.anchor.get_submodule(self.feature_module).register_forward_pre_hook(capture)
        try:logits=self.anchor(images)
        finally:handle.remove()
        if len(holder)!=1:raise ValueError('Feature module must execute exactly once')
        return logits,holder[0]

    def raw_from_features(self,logits,auxiliary,features,classes=None):
        classes=logits.argmax(1) if classes is None else classes
        diff=features[:,None,:]-self.centers[None,:,:]
        distances=((diff@self.precision)*diff).sum(-1)
        residual=features-self.background_mean
        background=((residual@self.background_precision)*residual).sum(-1)
        selected=distances.gather(1,classes[:,None]).squeeze(1)
        others=distances.masked_fill(F.one_hot(classes,self.classes).bool(),torch.inf).amin(1)
        d=features.shape[1]
        return torch.stack([-class_margin(auxiliary,classes),selected/d,(selected-background)/d,(selected-others)/d],1)

    def raw(self,images,classes=None):
        logits=self.model(images);auxiliary,features=self.anchor_features(images)
        return logits,auxiliary,self.raw_from_features(logits,auxiliary,features,classes)

    def score_from_raw(self,raw,mode):
        if mode=='anchor_margin':return raw[:,0]
        if mode=='distance':return raw[:,1]
        if mode=='relative':return raw[:,2]
        if mode=='class_gap':return raw[:,3]
        if mode=='fusion_relative':return ((raw[:,[0,2]]-self.component_mean[[0,2]])/self.component_std[[0,2]]).amax(1)
        raise ValueError(mode)

    def score(self,images,classes=None,mode='relative'):
        return self.score_from_raw(self.raw(images,classes)[2],mode)

    @torch.no_grad()
    def fit(self,features,labels):
        if not 0<self.shrinkage<=1:raise ValueError('Shrinkage must lie in (0,1]')
        x=features.detach().cpu().double();y=labels.cpu();d=x.shape[1]
        if any(int((y==c).sum())<2 for c in range(self.classes)):raise ValueError('Need >=2 samples in every class')
        centers=torch.stack([x[y==c].mean(0) for c in range(self.classes)])
        background=x.mean(0)
        def precision(residual,degrees):
            cov=residual.T@residual/degrees
            isotropic=cov.trace()/d
            cov=(1-self.shrinkage)*cov+self.shrinkage*isotropic.clamp_min(1e-12)*torch.eye(d,dtype=x.dtype)
            return torch.cholesky_inverse(torch.linalg.cholesky(cov))
        self.centers.copy_(centers);self.background_mean.copy_(background)
        self.precision.copy_(precision(x-centers[y],len(x)-self.classes))
        self.background_precision.copy_(precision(x-background,len(x)-1))

    @torch.no_grad()
    def fit_scales(self,raw):
        self.component_mean.copy_(raw.mean(0));self.component_std.copy_(raw.std(0,unbiased=False).clamp_min(1e-4))

    def state(self):
        return {'classes':self.classes,'feature_module':self.feature_module,'shrinkage':self.shrinkage,
                'buffers':{n:v.detach().cpu().clone() for n,v in self.named_buffers() if not n.startswith(('model.','anchor.'))}}

    def restore(self,state):
        if (state['classes'],state['feature_module'],state['shrinkage'])!=(self.classes,self.feature_module,self.shrinkage):
            raise ValueError('Support configuration differs')
        buffers=dict(self.named_buffers())
        for n,v in state['buffers'].items():buffers[n].copy_(v)
