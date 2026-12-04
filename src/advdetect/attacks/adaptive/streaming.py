"""逐点回调联合攻击，不在内存/磁盘保存完整图像轨迹。

family.model(images)返回主分类logits；family.evaluate(images,[name],classes)
返回(logits,{name:score},extra)。classes=None使用部署argmax，非None仅用于攻击。
observe(images,rows)必须按真实argmax、原阈值与预算累积见证；is_solved(rows,name)
读取此前已存在的有效见证。提前停止只以该验收结果为准。
"""
import numpy as np
import torch
from torch import nn
from torchattacks import APGD,Square


def _margin(logits,classes):
    other=logits.masked_fill(torch.nn.functional.one_hot(classes,logits.shape[1]).bool(),-torch.inf).amax(1)
    return logits.gather(1,classes[:,None]).squeeze(1)-other


def _targets(ranker,images,labels,count):
    with torch.no_grad():
        logits=ranker(images)
        order=logits.masked_fill(torch.nn.functional.one_hot(labels,logits.shape[1]).bool(),-torch.inf).argsort(1,descending=True)
    return order[:,:min(int(count),logits.shape[1]-1)]


def _solved(callback,rows,name,device):return torch.as_tensor(callback(rows,name),dtype=torch.bool,device=device)


def stream_joint_pgd(family,ranker,name,images,labels,rows,warm,calibration,config,observe,is_solved):
    rows=np.asarray(rows,dtype=np.int64);original=images.detach();epsilon=float(config['epsilon']);alpha=float(config['step_size'])
    tau=float(calibration['threshold']);scale=max(float(calibration['score_scale']),1e-8);slack=float(config.get('acceptance_slack',0.))
    order=_targets(ranker,original,labels,config['targets']);generator=torch.Generator(device=images.device).manual_seed(int(config['seed'])+int(rows[0])*997)
    solved=_solved(is_solved,rows,name,images.device);best=original.clone();events=[];gradient_steps=0;observations=0
    for rank in range(order.shape[1]):
        for weight in config['lambdas']:
            for restart in range(int(config['restarts'])):
                if solved.all():break
                if rank==0 and weight==config['lambdas'][0] and restart==0:x=warm.detach().clone()
                else:x=(original+(2*torch.rand(images.shape,generator=generator,device=images.device)-1)*epsilon).clamp(0,1)
                x[solved]=best[solved];target=order[:,rank]
                for step in range(int(config['steps'])+1):
                    observe(x,rows);observations+=1;hit=_solved(is_solved,rows,name,images.device)
                    newly=hit&~solved;best[newly]=x[newly];solved|=hit
                    if solved.all() or step==int(config['steps']):break
                    with torch.enable_grad():
                        current=x.detach().requires_grad_(True);logits,values,_=family.evaluate(current,[name],classes=target)
                        loss=torch.relu(float(config['kappa'])-_margin(logits,target))
                        loss=loss+float(weight)*torch.relu((values[name]-tau)/scale+slack)
                        gradient=torch.autograd.grad(loss[~solved].sum(),current)[0]
                    if not torch.isfinite(gradient).all():raise RuntimeError('Non-finite joint PGD gradient')
                    with torch.no_grad():
                        x=current-alpha*gradient.sign();x=torch.minimum(torch.maximum(x,original-epsilon),original+epsilon).clamp(0,1)
                        x[solved]=best[solved];x=x.detach()
                    gradient_steps+=1
                event={'target_rank':rank,'lambda':float(weight),'restart':restart,'last_step':step,'solved':int(solved.sum()),'batch_size':len(images)}
                events.append(event)
    return {'events':events,'gradient_update_batches':gradient_steps,'observed_candidate_batches':observations,'solved':solved.cpu().tolist(),
        'archive_policy':'retained witnesses and events only; every visited candidate passed through observer'}


class _AcceptedSuccess(Exception):pass


class _APGDSurrogate(nn.Module):
    def __init__(self,family,name,targets,rows,calibration,classifier_scale,slack,observe,is_solved):
        super().__init__();self.primary=family.model;self.family=family;self.name=name;self.targets=targets;self.rows=rows
        self.tau=float(calibration['threshold']);self.scale=max(float(calibration['score_scale']),1e-8)
        self.classifier_scale=float(classifier_scale);self.slack=slack;self.observe=observe;self.is_solved=is_solved;self.calls=0
    def forward(self,images):
        if len(images)!=len(self.targets):raise ValueError('Fixed APGD targets would be misaligned')
        logits,values,_=self.family.evaluate(images,[self.name],classes=self.targets)
        v=torch.minimum(_margin(logits,self.targets)/self.classifier_scale,(self.tau-values[self.name])/self.scale-self.slack)
        self.calls+=1;self.observe(images,self.rows)
        if _solved(self.is_solved,self.rows,self.name,images.device).all():raise _AcceptedSuccess()
        return torch.stack([torch.zeros_like(v),torch.asinh(v)],1)


def stream_joint_apgd(family,ranker,name,images,labels,rows,calibration,config,observe,is_solved):
    rows=np.asarray(rows,dtype=np.int64);order=_targets(ranker,images,labels,config['targets']);events=[]
    devices=[images.device.index if images.device.index is not None else torch.cuda.current_device()] if images.device.type=='cuda' else []
    for rank in range(order.shape[1]):
        for scale_index,scale in enumerate(config['classifier_scales']):
            if scale<=0:raise ValueError('Positive classifier scale required')
            for restart in range(int(config['restarts'])):
                active=(~_solved(is_solved,rows,name,images.device)).nonzero().flatten()
                if not len(active):break
                current_rows=rows[active.cpu().numpy()]
                wrapper=_APGDSurrogate(family,name,order[active,rank],current_rows,calibration,scale,float(config.get('acceptance_slack',0.)),observe,is_solved)
                backend=APGD(wrapper,norm='Linf',eps=float(config['epsilon']),steps=int(config['steps']),n_restarts=1,loss='ce',eot_iter=1,verbose=False)
                seed=int(config['seed'])+int(rows[0])*997+rank*101+scale_index*31+restart;early=False
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    if images.device.type=='cuda':torch.cuda.manual_seed_all(seed)
                    try:
                        best,acc,loss,best_adv=backend.attack_single_run(images[active],torch.zeros(len(active),dtype=torch.long,device=images.device))
                        observe(best,current_rows);observe(best_adv,current_rows)
                    except _AcceptedSuccess:early=True
                events.append({'target_rank':rank,'scale':float(scale),'restart':restart,'seed':seed,'forward_calls':wrapper.calls,
                    'early_stop_real_acceptance':early,'solved':int(_solved(is_solved,rows,name,images.device).sum()),'batch_size':len(images)})
    return {'events':events,'archive_policy':'observer sees every surrogate forward, best, and best_adv; no full trajectories retained'}


class _SquareSurrogate(nn.Module):
    def __init__(self,family,name,label,row,calibration,config,observe,is_solved):
        super().__init__();self.primary=family.model;self.family=family;self.name=name;self.label=int(label);self.row=np.asarray([row],dtype=np.int64)
        self.tau=float(calibration['threshold']);self.scale=max(float(calibration['score_scale']),1e-8)
        self.classifier_scale=float(config.get('classifier_scale',1.));self.slack=float(config.get('acceptance_slack',0.))
        self.observe=observe;self.is_solved=is_solved;self.calls=0;self.counterfactual_images=0
    def forward(self,images):
        if len(images)!=1:raise ValueError('One input per Square observer')
        classes=self.primary(images).shape[1];targets=torch.arange(classes,device=images.device);targets=targets[targets.ne(self.label)]
        repeated=images.repeat_interleave(classes-1,dim=0);logits,values,_=self.family.evaluate(repeated,[self.name],classes=targets)
        v=torch.minimum(_margin(logits,targets)/self.classifier_scale,(self.tau-values[self.name])/self.scale-self.slack).amax().reshape(1)
        self.calls+=1;self.counterfactual_images+=len(repeated);self.observe(images,self.row)
        if _solved(self.is_solved,self.row,self.name,images.device).all():raise _AcceptedSuccess()
        link=torch.asinh(v);link=torch.where(v.eq(0),torch.full_like(link,-torch.finfo(link.dtype).eps),link)
        return torch.stack([torch.zeros_like(link),link],1)


def stream_joint_square(family,name,image,label,row,calibration,config,observe,is_solved):
    if len(image)!=1 or int(config['queries'])<2:raise ValueError('Square requires one input and >=2 objective queries')
    devices=[image.device.index if image.device.index is not None else torch.cuda.current_device()] if image.device.type=='cuda' else []
    events=[]
    for restart in range(int(config['restarts'])):
        if _solved(is_solved,[row],name,image.device).all():break
        wrapper=_SquareSurrogate(family,name,label,row,calibration,config,observe,is_solved)
        backend=Square(wrapper,norm='Linf',eps=float(config['epsilon']),n_queries=int(config['queries'])-1,n_restarts=1,
            p_init=float(config.get('p_init',.8)),loss='margin',resc_schedule=True,verbose=False)
        seed=int(config['seed'])+int(row)*997+restart*101;early=False
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if image.device.type=='cuda':torch.cuda.manual_seed_all(seed)
            backend.init_hyperparam(image)
            try:count,best=backend.attack_single_run(image,torch.zeros(1,dtype=torch.long,device=image.device));observe(best,[row])
            except _AcceptedSuccess:early=True
        if wrapper.calls>int(config['queries']):raise AssertionError('Square objective budget exceeded')
        events.append({'restart':restart,'seed':seed,'objective_queries':wrapper.calls,'counterfactual_detector_images':wrapper.counterfactual_images,
            'extra_primary_images':wrapper.calls,'early_stop_real_acceptance':early})
    return {'events':events,'scope':'gradient-free search of white-box all-wrong-class constraints; not pure black-box or standard AutoAttack'}
