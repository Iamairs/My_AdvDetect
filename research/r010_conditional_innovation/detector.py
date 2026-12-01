"""跨模型条件创新量：正常鲁棒表示预测主模型logits，再检验标准化残差。"""
import torch
from torch import nn
import torch.nn.functional as F
from research.r008_robust_anchor.detector import class_margin


class ConditionalLogitInnovation(nn.Module):
    modes=('anchor_margin','predicted_margin','residual_mse','residual_white','directional','directional_abs','fusion_directional')
    def __init__(self,model=None,anchor=None,classes=10,dimension=512,feature_module='linear',ridge=.01,shrinkage=.1):
        super().__init__();self.model=model;self.anchor=anchor
        self.classes=classes;self.dimension=dimension;self.feature_module=feature_module;self.ridge=ridge;self.shrinkage=shrinkage
        for network in [model,anchor]:
            if network is not None:network.eval().requires_grad_(False)
        for name,value in {'feature_mean':torch.zeros(dimension),'feature_std':torch.ones(dimension),
            'coefficient':torch.zeros(dimension,classes),'logit_mean':torch.zeros(classes),'residual_mean':torch.zeros(classes),
            'residual_covariance':torch.eye(classes),'precision':torch.eye(classes),
            'component_mean':torch.zeros(2),'component_std':torch.ones(2)}.items():self.register_buffer(name,value)

    def predict(self,features):
        return ((features-self.feature_mean)/self.feature_std)@self.coefficient+self.logit_mean

    def raw_from_cache(self,logits,auxiliary,features,classes=None):
        classes=logits.argmax(1) if classes is None else classes
        predicted=self.predict(features);residual=logits-predicted-self.residual_mean
        selected=residual.gather(1,classes[:,None])
        covariance=self.residual_covariance
        variance=covariance.diag()[classes,None]+covariance.diag()[None,:]-2*covariance[classes,:]
        normalized=(selected-residual)/variance.clamp_min(1e-8).sqrt()
        diagonal=F.one_hot(classes,self.classes).bool()
        direction=normalized.masked_fill(diagonal,-torch.inf).amax(1)
        absolute=normalized.abs().masked_fill(diagonal,-torch.inf).amax(1)
        return torch.stack([-class_margin(auxiliary,classes),-class_margin(predicted,classes),
            residual.square().mean(1),((residual@self.precision)*residual).sum(1)/self.classes,direction,absolute],1)

    def raw(self,images,classes=None):
        if self.model is None or self.anchor is None:raise ValueError('Networks required for image inference')
        holder=[]
        def capture(module,args):holder.append(args[0])
        handle=self.anchor.get_submodule(self.feature_module).register_forward_pre_hook(capture)
        try:auxiliary=self.anchor(images)
        finally:handle.remove()
        if len(holder)!=1:raise ValueError('Expected exactly one reference feature')
        logits=self.model(images)
        return logits,auxiliary,self.raw_from_cache(logits,auxiliary,holder[0],classes)

    def score_from_raw(self,raw,mode):
        if mode in self.modes[:-1]:return raw[:,self.modes.index(mode)]
        if mode=='fusion_directional':return ((raw[:,[0,4]]-self.component_mean)/self.component_std).amax(1)
        raise ValueError(mode)

    def score(self,images,classes=None,mode='directional'):
        return self.score_from_raw(self.raw(images,classes)[2],mode)

    @torch.no_grad()
    def fit(self,features,logits):
        if self.ridge<=0 or not 0<self.shrinkage<=1:raise ValueError('Positive ridge and covariance shrinkage required')
        x=features.detach().cpu().double();y=logits.detach().cpu().double()
        mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-5);center=y.mean(0);design=(x-mean)/std
        gram=design.T@design+float(self.ridge)*len(x)*torch.eye(x.shape[1],dtype=x.dtype)
        coefficient=torch.linalg.solve(gram,design.T@(y-center))
        residual=y-(design@coefficient+center);rmean=residual.mean(0);residual-=rmean
        cov=residual.T@residual/(len(x)-1)
        cov=(1-self.shrinkage)*cov+self.shrinkage*(cov.trace()/self.classes).clamp_min(1e-12)*torch.eye(self.classes,dtype=x.dtype)
        for name,value in [('feature_mean',mean),('feature_std',std),('coefficient',coefficient),('logit_mean',center),
            ('residual_mean',rmean),('residual_covariance',cov),('precision',torch.cholesky_inverse(torch.linalg.cholesky(cov)))]:
            getattr(self,name).copy_(value)

    @torch.no_grad()
    def fit_scales(self,raw):
        self.component_mean.copy_(raw[:,[0,4]].mean(0));self.component_std.copy_(raw[:,[0,4]].std(0,unbiased=False).clamp_min(1e-4))

    def state(self):
        return {'classes':self.classes,'dimension':self.dimension,'feature_module':self.feature_module,'ridge':self.ridge,'shrinkage':self.shrinkage,
            'buffers':{n:v.detach().cpu().clone() for n,v in self.named_buffers() if not n.startswith(('model.','anchor.'))}}

    def restore(self,state):
        for n in ['classes','dimension','feature_module','ridge','shrinkage']:
            if getattr(self,n)!=state[n]:raise ValueError('Innovation configuration differs: '+n)
        buffers=dict(self.named_buffers())
        for name,value in state['buffers'].items():buffers[name].copy_(value)
