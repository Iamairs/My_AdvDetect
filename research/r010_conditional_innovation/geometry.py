"""固定参照分数时，残差接受区是否包含错误输出；不证明像素扰动可达。"""
import torch


def minimum_wrong_output_scores(center,covariance,labels):
    """返回任一错误argmax区域的分数下确界；边界平局按极限解释。"""
    count,classes=center.shape
    selected=center.gather(1,labels[:,None]);gap=(selected-center).clamp_min(0)
    diagonal=covariance.diag()
    variance=(diagonal[:,None]+diagonal[None,:]-2*covariance).clamp_min(1e-8)
    true_mask=torch.nn.functional.one_hot(labels,classes).bool()
    mse=(gap.square()/(2*classes)).masked_fill(true_mask,torch.inf).amin(1)
    white=(gap.square()/(variance[labels,:]*classes)).masked_fill(true_mask,torch.inf).amin(1)
    differences=center[:,None,:]-center[:,:,None]  # h_t - h_c
    q=differences/variance.sqrt()[None,:,:]
    pair_diagonal=torch.eye(classes,dtype=torch.bool,device=center.device)[None,:,:]
    directional=q.masked_fill(pair_diagonal,-torch.inf).amax(2).masked_fill(true_mask,torch.inf).amin(1)
    absolute=q.clamp_min(0).masked_fill(pair_diagonal,-torch.inf).amax(2).masked_fill(true_mask,torch.inf).amin(1)
    return {'residual_mse':mse,'residual_white':white,'directional':directional,'directional_abs':absolute}
