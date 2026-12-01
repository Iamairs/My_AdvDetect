"""固定条件均值，预测有界输入相关误差尺度；保留尺度分支完整输入梯度。"""
import torch
from torch import nn
from .detector import ConditionalLogitInnovation


class HeteroscedasticInnovation(ConditionalLogitInnovation):
    extra_modes=('conditional_white','conditional_directional','conditional_directional_abs','conditional_nll')
    modes=ConditionalLogitInnovation.modes+extra_modes
    def __init__(self,*args,variance_hidden=64,log_variance_bound=3.,**kwargs):
        super().__init__(*args,**kwargs)
        self.variance_hidden=variance_hidden;self.log_variance_bound=log_variance_bound
        if log_variance_bound<=0:raise ValueError('Positive variance bound required')
        self.variance_head=nn.Sequential(nn.Linear(self.dimension,variance_hidden),nn.GELU(),nn.Linear(variance_hidden,self.classes))
        nn.init.zeros_(self.variance_head[-1].weight);nn.init.zeros_(self.variance_head[-1].bias)
        self.variance_head.requires_grad_(False)
        self.register_buffer('base_variance',torch.ones(self.classes))
        self.register_buffer('correlation',torch.eye(self.classes));self.register_buffer('correlation_precision',torch.eye(self.classes))
        self.register_buffer('correlation_logdet',torch.tensor(0.))

    @torch.no_grad()
    def configure_noise(self):
        variance=self.residual_covariance.diag().clamp_min(1e-8)
        correlation=self.residual_covariance/torch.sqrt(variance[:,None]*variance[None,:])
        self.base_variance.copy_(variance);self.correlation.copy_(correlation)
        self.correlation_precision.copy_(torch.cholesky_inverse(torch.linalg.cholesky(correlation)))
        self.correlation_logdet.copy_(torch.linalg.slogdet(correlation)[1])

    def log_scale(self,features):
        standardized=(features-self.feature_mean)/self.feature_std
        return self.log_variance_bound*torch.tanh(self.variance_head(standardized)/self.log_variance_bound)

    def sigma(self,features):return self.base_variance.sqrt()*torch.exp(.5*self.log_scale(features))

    def raw_from_cache(self,logits,auxiliary,features,classes=None):
        base=ConditionalLogitInnovation.raw_from_cache(self,logits,auxiliary,features,classes)
        classes=logits.argmax(1) if classes is None else classes
        residual=logits-self.predict(features)-self.residual_mean;sigma=self.sigma(features);u=residual/sigma
        white=((u@self.correlation_precision)*u).sum(1)/self.classes
        selected=residual.gather(1,classes[:,None]);sigma_c=sigma.gather(1,classes[:,None])
        variance=sigma_c.square()+sigma.square()-2*self.correlation[classes,:]*sigma_c*sigma
        q=(selected-residual)/variance.clamp_min(1e-8).sqrt();mask=torch.nn.functional.one_hot(classes,self.classes).bool()
        directional=q.masked_fill(mask,-torch.inf).amax(1);absolute=q.abs().masked_fill(mask,-torch.inf).amax(1)
        nll=.5*(white*self.classes+2*sigma.log().sum(1)+self.correlation_logdet)/self.classes
        return torch.cat([base,torch.stack([white,directional,absolute,nll],1)],1)

    def score_from_raw(self,raw,mode):
        if mode in ConditionalLogitInnovation.modes[:6]:return raw[:,ConditionalLogitInnovation.modes.index(mode)]
        if mode=='fusion_directional':return ((raw[:,[0,4]]-self.component_mean)/self.component_std).amax(1)
        if mode in self.extra_modes:return raw[:,6+self.extra_modes.index(mode)]
        raise ValueError(mode)

    def state(self):
        state=super().state();state.update(variance_hidden=self.variance_hidden,log_variance_bound=self.log_variance_bound,
            variance_head={n:v.detach().cpu().clone() for n,v in self.variance_head.state_dict().items()})
        return state

    def restore(self,state):
        if state['variance_hidden']!=self.variance_hidden or state['log_variance_bound']!=self.log_variance_bound:raise ValueError('Variance architecture differs')
        super().restore(state);self.variance_head.load_state_dict(state['variance_head'],strict=True);self.variance_head.eval().requires_grad_(False)

    @torch.no_grad()
    def fixed_reference_geometry(self,features,labels):
        center=self.predict(features)+self.residual_mean;sigma=self.sigma(features)
        gap=(center.gather(1,labels[:,None])-center).clamp_min(0);selected=sigma.gather(1,labels[:,None])
        variance=selected.square()+sigma.square()-2*self.correlation[labels,:]*selected*sigma
        mask=torch.nn.functional.one_hot(labels,self.classes).bool()
        white=(gap.square()/variance.clamp_min(1e-8)/self.classes).masked_fill(mask,torch.inf).amin(1)
        covariance=sigma[:,:,None]*sigma[:,None,:]*self.correlation[None,:,:]
        variance_all=(sigma[:,:,None].square()+sigma[:,None,:].square()-2*covariance).clamp_min(1e-8)
        q=(center[:,None,:]-center[:,:,None])/variance_all.sqrt()
        diagonal=torch.eye(self.classes,dtype=torch.bool,device=center.device)[None,:,:]
        directional=q.masked_fill(diagonal,-torch.inf).amax(2).masked_fill(mask,torch.inf).amin(1)
        return {'conditional_white':white,'conditional_directional':directional}
