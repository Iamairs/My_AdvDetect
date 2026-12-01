"""库APGD攻击联合接受条件的二类代理；不是标准AutoAttack结果。"""
import numpy as np
import torch
from torch import nn
from torchattacks import APGD
from research.r008_robust_anchor.detector import class_margin as margin


class JointSurrogate(nn.Module):
    def __init__(self,family,name,targets,threshold,score_scale,classifier_scale,indices):
        super().__init__();self.primary=family.model;self.family=family;self.name=name
        self.register_buffer('targets',targets);self.threshold=float(threshold)
        self.score_scale=max(float(score_scale),1e-8);self.classifier_scale=float(classifier_scale)
        if self.classifier_scale<=0:raise ValueError('Classifier scale must be positive')
        self.indices=np.asarray(indices);self.frames=[];self.solved=torch.zeros(len(targets),dtype=torch.bool,device=targets.device)
    def forward(self,images):
        if len(images)!=len(self.targets):raise ValueError('APGD subset would misalign fixed targets; use attack_single_run')
        logits,scores,_=self.family.evaluate(images,[self.name],classes=self.targets)
        classified=margin(logits,self.targets)/self.classifier_scale
        accepted=(self.threshold-scores[self.name])/self.score_scale
        conjunction=torch.minimum(classified,accepted)
        # asinh is strictly increasing and keeps sign, while avoiding CE underflow.
        binary=torch.stack([torch.zeros_like(conjunction),torch.asinh(conjunction)],1)
        with torch.no_grad():
            self.solved|=conjunction.gt(0)&logits.argmax(1).eq(self.targets)&torch.isfinite(conjunction)
            self.frames.append(images.detach().cpu().clone())
        return binary


def attack_batch(family,name,images,labels,indices,calibration,config):
    with torch.no_grad():
        ranking=family.detector.anchor(images)
        ranking=ranking.masked_fill(torch.nn.functional.one_hot(labels,ranking.shape[1]).bool(),-torch.inf)
        targets=ranking.argsort(1,descending=True)
    solved=torch.zeros(len(images),dtype=torch.bool,device=images.device);frames=[];positions=[];events=[]
    gpu_devices=[images.device.index if images.device.index is not None else torch.cuda.current_device()] if images.device.type=='cuda' else []
    for rank in range(min(int(config['targets']),ranking.shape[1]-1)):
        for scale_index,scale in enumerate(config['classifier_scales']):
            for restart in range(int(config['restarts'])):
                active=(~solved).nonzero().flatten()
                if not len(active):break
                local_indices=np.asarray(indices)[active.cpu().numpy()]
                wrapper=JointSurrogate(family,name,targets[active,rank],calibration['threshold'],calibration['score_scale'],scale,local_indices)
                backend=APGD(wrapper,norm='Linf',eps=float(config['epsilon']),steps=int(config['steps']),n_restarts=1,loss='ce',eot_iter=1,verbose=False)
                seed=int(config['seed'])+int(indices[0])*997+rank*101+scale_index*31+restart
                with torch.random.fork_rng(devices=gpu_devices):
                    torch.manual_seed(seed)
                    if images.device.type=='cuda':torch.cuda.manual_seed_all(seed)
                    best,acc,loss,best_adv=backend.attack_single_run(images[active],torch.zeros(len(active),dtype=torch.long,device=images.device))
                for candidate in [*wrapper.frames,best.detach().cpu(),best_adv.detach().cpu()]:
                    frames.append(candidate);positions.append(local_indices.copy())
                solved[active]|=wrapper.solved
                events.append({'target_rank':rank,'scale':float(scale),'restart':restart,'seed':seed,
                    'forward_calls':len(wrapper.frames),'solved':int(solved.sum()),'batch_size':len(images)})
                print('Joint APGD',name,events[-1],flush=True)
    return {'images':torch.cat(frames),'indices':np.concatenate(positions),'events':events,'own_success':solved.cpu(),
        'attack':'torchattacks.APGD/CE on asinh(min(target_margin/scale,(tau-target_score)/score_scale)); actual argmax checked by common pool'}
