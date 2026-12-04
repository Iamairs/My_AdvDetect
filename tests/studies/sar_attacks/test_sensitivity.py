import unittest
import torch
from torch import nn
from torch.nn import functional as F
from advdetect.attacks.standard.scattering import ASCMRenderer
from research.r016_sar_attack_reproduction.sensitivity import coordinate_calibration, energy_pool, variant_grid, ResponseGain, sraw_variant
from research.r016_sar_attack_reproduction.oracles import sraw_author


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_zero_aligned_identity_and_author_resampling_difference(self):
        torch.manual_seed(4); image=torch.rand(1,1,32,32); d=torch.zeros(3,3,2)
        aligned=F.grid_sample(image,variant_grid(32,32,d,'pixel_centers'),align_corners=False)
        author=F.grid_sample(image,variant_grid(32,32,d,'author'),align_corners=False)
        torch.testing.assert_close(aligned,image,atol=6e-6,rtol=0)
        self.assertGreater(float((author-image).abs().max()),.1)

    def test_aligned_grid_matches_author_tps_with_changed_query(self):
        ns=sraw_author(); torch.manual_seed(2); d=(torch.randn(3,3,2)*.01).requires_grad_()
        obj=ns['SRAWAttack'](nn.Identity(),device='cpu')
        tps=ns['TPS']((32,32),device='cpu')
        tps.grid=tps.grid.clone()
        q=torch.linspace(-1+1/32,1-1/32,32)
        yy,xx=torch.meshgrid(q,q,indexing='ij')
        tps.grid[0,:,0]=xx.flatten();tps.grid[0,:,1]=yy.flatten()
        expected=tps(obj.grid_points_src()[None],obj.grid_points_trg(d)[None])
        actual=variant_grid(32,32,d,'pixel_centers')
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        g1=torch.autograd.grad(actual.square().mean(),d,retain_graph=True)[0]
        g2=torch.autograd.grad(expected.square().mean(),d)[0]
        torch.testing.assert_close(g1,g2,atol=0,rtol=0)

    def test_coordinate_map_and_energy_mask_use_rendered_row_column(self):
        renderer=ASCMRenderer(); cal=coordinate_calibration(renderer)
        image=torch.zeros(1,1,128,128);image[:,:,30:40,75:85]=1
        mask=energy_pool(image,cal,.02)
        rows,cols=torch.nonzero(mask,as_tuple=True)
        self.assertGreater(float((cal['rows'][rows]<50).float().mean()),.9)
        self.assertGreater(float((cal['cols'][cols]>60).float().mean()),.9)
        self.assertEqual(int(mask.sum()),155)
        theta=torch.tensor([[[1.,40.,60.,0.,0.,0.,0.]]],requires_grad=True)
        scaled=ResponseGain(renderer,.5)(theta)
        torch.testing.assert_close(scaled,renderer(theta)*.5,atol=0,rtol=0)
        self.assertGreater(float(torch.autograd.grad(scaled.sum(),theta)[0].abs().sum()),0)

    def test_best_iterate_never_loses_a_success_and_respects_bounds(self):
        class Toy(nn.Module):
            def forward(self,x):
                v=x[:,:,10:20,10:20].mean((1,2,3))
                return torch.stack([v,.5-v],1)
        torch.manual_seed(6); image=torch.rand(1,1,32,32)
        cfg=dict(query_mode='pixel_centers',center_noise_scale=.01,edge_noise_scale=.1,steps=8,rho=.02)
        adv,info=sraw_variant(Toy().eval(),image,torch.tensor([0]),cfg)
        self.assertLessEqual(float((info['displacement'].abs()-info['control_point_radius']).max()),0)
        expected=F.grid_sample(image,variant_grid(32,32,info['displacement'],'pixel_centers'),align_corners=False)
        torch.testing.assert_close(adv,expected,atol=0,rtol=0)
        if any(h['wrong'] for h in info['history']): self.assertNotEqual(int(Toy()(adv).argmax()),0)


if __name__=='__main__':unittest.main()
