"""Discover feature checkpoints from an executed PyTorch backbone."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torchvision.models.swin_transformer import SwinTransformer, SwinTransformerBlock


@dataclass(frozen=True)
class Point:
    path: str
    source: str
    pre: bool = False


_ACTIVATION = (nn.ReLU, nn.ReLU6, nn.GELU, nn.SiLU, nn.Hardswish, nn.LeakyReLU)
_NORMALIZATION = (nn.BatchNorm1d,nn.BatchNorm2d,nn.BatchNorm3d,nn.LayerNorm,nn.GroupNorm)


def _descends(path,parent):
    return path.startswith(parent+'.')


@torch.inference_mode()
def discover(model, example, nclasses):
    backbone = getattr(model,'backbone',model)
    modules = dict(backbone.named_modules())
    calls = []
    handles = []
    for name,unit in modules.items():
        if not name:
            continue
        def hook(_unit,inputs,output,path=name):
            if torch.is_tensor(output) and 2 <= output.ndim <= 5 and output.shape[0]==len(example):
                calls.append((path,tuple(output.shape),tuple(inputs[0].shape) if inputs and torch.is_tensor(inputs[0]) else ()))
        handles.append(unit.register_forward_hook(hook))
    try:
        output = model(example)
    finally:
        for handle in handles:
            handle.remove()
    if not torch.is_tensor(output) or output.shape!=(len(example),nclasses):
        raise ValueError('Expected batched classifier logits')
    count = Counter(x[0] for x in calls)
    order = [name for name,_,_ in calls if count[name]==1]
    executed = set(order)
    repeated = set()
    for parent,container in modules.items():
        if not isinstance(container,(nn.Sequential,nn.ModuleList)):
            continue
        children = [(f'{parent}.{child}' if parent else child,unit) for child,unit in container.named_children()]
        types = Counter(type(unit) for path,unit in children if path in executed and list(unit.children()))
        repeated.update(path for path,unit in children if path in executed and types[type(unit)]>=2)
    if isinstance(backbone, SwinTransformer):
        picked = [Point(path, 'swin_block') for path in order if isinstance(modules[path], SwinTransformerBlock)]
    elif repeated:
        picked = [Point(path,'repeated_block') for path in order if path in repeated and
                  not any(_descends(path,other) for other in repeated)]
    else:
        leaves = [path for path in order if not list(modules[path].children())]
        def depthwise(module):
            return (isinstance(module,nn.Conv2d) and module.in_channels>1 and
                    module.groups==module.in_channels and max(module.kernel_size)>1)
        def finish(start):
            end = start
            while end+1<len(leaves) and isinstance(modules[leaves[end+1]],(*_ACTIVATION,*_NORMALIZATION)):
                end += 1
            return leaves[end]
        picked = []
        for idx,path in enumerate(leaves):
            if not depthwise(modules[path]):
                continue
            for j in range(idx+1,len(leaves)):
                conv = modules[leaves[j]]
                if isinstance(conv,nn.Conv2d):
                    if conv.kernel_size==(1,1) and conv.groups==1:
                        picked.append(Point(finish(j),'depthwise_pointwise_block'))
                    break
        if not picked:
            picked = [Point(finish(i),'conv_activation') for i,path in enumerate(leaves)
                      if isinstance(modules[path],nn.Conv2d) and modules[path].out_channels!=nclasses]
    heads = [name for name,_,shape in calls if name in executed and len(shape)==2 and
             isinstance(modules[name],nn.Linear) and modules[name].out_features==nclasses]
    if heads:
        picked.append(Point(heads[-1],'classification_head_input',True))
    if not picked:
        raise RuntimeError('The tracing rules did not recognize a usable feature checkpoint')
    return picked


def pool(tensor, prefix, *, channels_last=False):
    if tensor.ndim==2:
        return tensor
    if tensor.ndim==3:
        return tensor[:,prefix:].mean(1)
    if channels_last and tensor.ndim == 4:
        return tensor.mean((1, 2))
    return tensor.flatten(2).mean(2)


@torch.inference_mode()
def capture(model,points,batch_iter,device):
    backbone = getattr(model,'backbone',model)
    modules = dict(backbone.named_modules())
    prefix = int(getattr(backbone,'num_prefix_tokens',0))
    channels_last = isinstance(backbone, SwinTransformer)
    values,handles = {},[]
    for point in points:
        def pre(_unit,inputs,key=point.path):
            values[key] = pool(inputs[0], prefix, channels_last=channels_last)
        def post(_unit,_inputs,output,key=point.path):
            values[key] = pool(output, prefix, channels_last=channels_last)
        register = modules[point.path].register_forward_pre_hook if point.pre else modules[point.path].register_forward_hook
        handles.append(register(pre if point.pre else post))
    logits, representations = [],[]
    try:
        for batch in batch_iter:
            values.clear()
            output = model(batch.to(device))
            if set(values)!={p.path for p in points}:
                raise ValueError('The discovered execution path changed')
            logits.append(output.cpu().numpy())
            representations.append([values[p.path].cpu() for p in points])
    finally:
        for handle in handles:
            handle.remove()
    return np.concatenate(logits),[torch.cat(group) for group in zip(*representations,strict=True)]


def unique_representations(points, features):
    keep, aliases = [],{}
    for i,(p,x) in enumerate(zip(points,features,strict=True)):
        alias = next((k for k in keep if features[k].shape==x.shape and
                      torch.allclose(features[k],x,atol=1e-6,rtol=1e-6)),None)
        if alias is None:
            keep.append(i)
        else:
            aliases[p.path] = points[alias].path
    return keep,aliases
