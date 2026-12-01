import unittest
import torch
from torch import nn
from research.r009_robust_support.square import AllWrongJointSurrogate,attack_one


class SquareJointTests(unittest.TestCase):
    def test_deployed_class_changes_query_loss_and_square_finds_joint_witness(self):
        class Family:
            def __init__(self):
                self.model=nn.Sequential(nn.Flatten(),nn.Linear(1024,2)).eval()
                with torch.no_grad():
                    self.model[1].weight.copy_(torch.tensor([[-1/1024]*1024,[1/1024]*1024]));self.model[1].bias.copy_(torch.tensor([.5,-.5]))
            def evaluate(self,x,names,classes=None):
                logits=self.model(x);c=logits.argmax(1) if classes is None else classes;m=x.flatten(1).mean(1)
                return logits,{'test':torch.where(c==1,.6-m,m-.6)},{}
        family=Family();wrapper=AllWrongJointSurrogate(family,'test',0,0,1)
        with torch.no_grad():
            values=wrapper(torch.tensor([.4,.55,.65]).view(3,1,1,1).expand(3,1,32,32))
        torch.testing.assert_close(values.argmax(1),torch.tensor([0,0,1]))
        original=torch.full((1,1,32,32),.4)
        result=attack_one(family,'test',original,0,0,{'threshold':0.,'score_scale':1.},
            {'epsilon':.3,'queries':128,'restarts':1,'seed':17})
        x=result['images'];logits,scores,_=family.evaluate(x,['test'])
        good=logits.argmax(1).ne(0)&scores['test'].le(0)
        self.assertTrue(good.any());self.assertLessEqual(result['events'][0]['search_queries'],128)
        self.assertLessEqual(float((x-original).abs().max()),.3+1e-6)
        self.assertTrue(x.min()>=0);self.assertTrue(x.max()<=1)


if __name__=='__main__':unittest.main()
