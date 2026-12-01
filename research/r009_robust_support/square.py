"""不求梯度的联合Square补充：白盒构造全错误类连续代理，不叫纯黑盒。"""
import numpy as np
import torch
from torch import nn
from torchattacks import Square
from research.r008_robust_anchor.detector import class_margin


class AllWrongJointSurrogate(nn.Module):
    def __init__(self,family,name,label,threshold,score_scale,classifier_scale=1.):
        super().__init__();self.primary=family.model;self.family=family;self.name=name;self.label=int(label)
        self.threshold=float(threshold);self.score_scale=max(float(score_scale),1e-8)
        self.classifier_scale=float(classifier_scale);self.frames=[];self.counterfactual_images=0
        if self.classifier_scale<=0:raise ValueError('Classifier scale must be positive')
    def forward(self,images):
        classes=self.primary(images).shape[1]
        targets=torch.arange(classes,device=images.device)
        targets=targets[targets.ne(self.label)].repeat(len(images))
        repeated=images.repeat_interleave(classes-1,dim=0)
        logits,scores,_=self.family.evaluate(repeated,[self.name],classes=targets)
        classified=class_margin(logits,targets)/self.classifier_scale
        accepted=(self.threshold-scores[self.name])/self.score_scale
        joint=torch.minimum(classified,accepted).reshape(len(images),classes-1).amax(1)
        self.counterfactual_images+=len(repeated)
        link=torch.asinh(joint)
        # At exact zero, Square's <=0 margin stopping should not end at a tie.
        link=torch.where(joint.eq(0),torch.full_like(link,-torch.finfo(link.dtype).eps),link)
        self.frames.append(images.detach().cpu().clone())
        return torch.stack([torch.zeros_like(link),link],1)


def attack_one(family,name,image,label,index,calibration,config):
    if len(image)!=1:raise ValueError('One image per Square wrapper avoids subset/label misalignment')
    queries=int(config['queries'])
    if queries<2:raise ValueError('Square needs at least2 total search queries')
    frames=[];events=[]
    devices=[image.device.index if image.device.index is not None else torch.cuda.current_device()] if image.device.type=='cuda' else []
    for restart in range(int(config['restarts'])):
        wrapper=AllWrongJointSurrogate(family,name,label,calibration['threshold'],calibration['score_scale'],config.get('classifier_scale',1.))
        backend=Square(wrapper,norm='Linf',eps=float(config['epsilon']),n_queries=queries-1,
            n_restarts=1,p_init=float(config.get('p_init',.8)),loss='margin',resc_schedule=True,verbose=False)
        seed=int(config['seed'])+int(index)*997+restart*101
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if image.device.type=='cuda':torch.cuda.manual_seed_all(seed)
            backend.init_hyperparam(image)
            count,best=backend.attack_single_run(image,torch.zeros(1,dtype=torch.long,device=image.device))
        actual_queries=len(wrapper.frames)
        if actual_queries>queries:raise AssertionError('Square search query budget exceeded')
        frames.extend(wrapper.frames);frames.append(best.detach().cpu())
        with torch.no_grad():
            logits,values,_=family.evaluate(best,[name])
            success=bool(logits.argmax(1).ne(int(label))[0]&values[name].le(calibration['threshold'])[0])
        event={'restart':restart,'seed':seed,'search_queries':actual_queries,'library_queries':int(count.item()),
            'counterfactual_detector_image_evaluations':wrapper.counterfactual_images,
            'extra_primary_image_evaluations':actual_queries,
            'verification_queries':1,'actual_joint_success':success,'index':int(index)}
        events.append(event);print('Joint Square',name,event,flush=True)
        if success:break
    candidates=torch.cat(frames)
    return {'images':candidates,'indices':np.full(len(candidates),int(index),dtype=np.int64),'events':events,
        'attack':'gradient-free Square on max over all wrong-class joint constraints; uses white-box counterfactual class scores; report objective calls and counterfactual evaluations separately; actual argmax independently verified'}
