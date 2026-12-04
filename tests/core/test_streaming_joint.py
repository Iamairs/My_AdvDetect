from pathlib import Path
import sys
import unittest
import numpy as np
import torch
from torch import nn

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from advdetect.attacks.adaptive.streaming import stream_joint_pgd,stream_joint_apgd,stream_joint_square


class StreamingJointTests(unittest.TestCase):
    def test_all_three_searches_require_actual_accepted_error_and_stream_candidates(self):
        class Family:
            def __init__(self):
                self.model=nn.Sequential(nn.Flatten(),nn.Linear(1024,2)).eval()
                with torch.no_grad():
                    self.model[1].weight.copy_(torch.tensor([[-1/1024]*1024,[1/1024]*1024]));self.model[1].bias.copy_(torch.tensor([.5,-.5]))
                self.model.requires_grad_(False)
            def evaluate(self,x,names,classes=None):
                logits=self.model(x);c=logits.argmax(1) if classes is None else classes;m=x.flatten(1).mean(1)
                return logits,{'test':torch.where(c==1,.6-m,m-.6)},{}
        family=Family();original=torch.full((1,1,32,32),.4);y=torch.tensor([0]);cal={'threshold':0.,'score_scale':1.}
        for name in ['pgd','apgd','square']:
            flags=np.zeros(1,dtype=bool);witness=original.clone();calls=[]
            def solved(rows,method):return flags[np.asarray(rows,dtype=int)]
            @torch.no_grad()
            def observe(x,rows):
                rows=np.asarray(rows,dtype=int);self.assertLessEqual(float((x-original[rows]).abs().max()),.3+1e-6)
                self.assertTrue(x.min()>=0);self.assertTrue(x.max()<=1)
                logits,scores,_=family.evaluate(x,['test']);hit=logits.argmax(1).ne(y[rows])&scores['test'].le(0)
                for j,row in enumerate(rows):
                    if hit[j]:flags[row]=True;witness[row]=x[j]
                calls.append(len(x))
            observe(original,[0]);self.assertFalse(flags.any())
            common={'epsilon':.3,'seed':17,'restarts':1,'acceptance_slack':.001}
            if name=='pgd':
                result=stream_joint_pgd(family,family.model,'test',original,y,[0],original,cal,
                    {**common,'step_size':.05,'steps':20,'targets':1,'lambdas':[1.],'kappa':.1},observe,solved)
            elif name=='apgd':
                result=stream_joint_apgd(family,family.model,'test',original,y,[0],cal,
                    {**common,'steps':20,'targets':1,'classifier_scales':[1.]},observe,solved)
            else:
                result=stream_joint_square(family,'test',original,0,0,cal,{**common,'queries':128},observe,solved)
                self.assertLessEqual(result['events'][0]['objective_queries'],128)
            self.assertTrue(flags.all(),name);self.assertGreater(len(calls),1);self.assertNotIn('images',result)
            logits,values,_=family.evaluate(witness,['test']);self.assertTrue(logits.argmax(1).ne(y).all());self.assertTrue(values['test'].le(0).all())


if __name__=='__main__':unittest.main()
