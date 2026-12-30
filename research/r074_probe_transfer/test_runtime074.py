"""不读取真实评测图片。覆盖分段边界、设备切换、报警阈值与低负载重放。"""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import cpu074 as cpu
import run074 as run
import scope074 as active
import gpu074 as gpu
from single074 import Detector


class Runtime(unittest.TestCase):
    def test_scope(self):
        old=run.ev.DONE
        with active.active_only():
            self.assertEqual(run.ev.DONE,active.DONE)
            for t in active.TARGETS:
                tags=run.ev.groups(t)
                self.assertEqual(len(tags),25)
                self.assertEqual([k for k in tags if k.startswith("q8")],[])
                self.assertEqual(sum("__" in k for k in tags),12)
                self.assertTrue(set(active.S["controls"])<=set(tags))
        self.assertEqual(run.ev.DONE,old)
        self.assertEqual(run.ev.groups,active.original_groups)

    def test_gpu_wait_without_fallback(self):
        p=gpu.Pace.__new__(gpu.Pace)
        p.last=0
        p.rest=0
        p.temperature=Mock(side_effect=[76,75,74])
        p.report=run.time.monotonic()
        with patch.object(gpu.time,"sleep") as wait:
            p()
            self.assertEqual(wait.call_count,2)
        self.assertFalse(gpu.CFG["cpu_fallback"])

    def test_gpu_only_metadata(self):
        with patch.object(gpu,"capture",return_value={"pred":torch.arange(5)}):
            x=gpu.GPU.capture(torch.arange(5),None,None,None)
            self.assertEqual(x["cuda"].tolist(),[1]*5)
        with self.assertRaises(ValueError):
            gpu.GPU(Mock(net=torch.nn.Linear(1,2)),{})

    def test_cpu_batches(self):
        x=np.arange(35,dtype=np.float32).reshape(-1,1,1,1)
        batches=list(cpu.batches(x))
        self.assertEqual([n for _,n in batches],[16,16,3])
        np.testing.assert_array_equal(np.concatenate([v[:n].numpy() for v,n in batches]),x)
        self.assertTrue(torch.all(batches[-1][0][3:]==34.))

    def test_whole_batch_fallback(self):
        p=Mock()
        p.go.return_value=True
        p.side_effect=run.Switch()
        x=np.arange(17,dtype=np.float32).reshape(-1,1,1,1)
        with patch.object(cpu,"low_priority"),patch.object(cpu,"cpu_models",return_value=(None,None)),\
                patch.object(run,"vectors",side_effect=lambda a,*_:{"v":a+1}) as fn:
            m=run.Execution("resnet18",p)
            row=m.capture(x,None,None,p)
            self.assertEqual(fn.call_count,2)
            self.assertEqual((m.cpu_count,m.gpu_count),(2,0))
            self.assertEqual(p.check_cpu.call_count,2)
            self.assertEqual(len(row["cuda"]),len(x))
            self.assertTrue(torch.all(row["cuda"]==0))
            np.testing.assert_array_equal(row["v"].numpy(),x+1)

    def test_thermal(self):
        m=run.Pace(Mock())
        with patch.object(m,"temperature",return_value=cpu.C["gpu_limit"]+1):
            self.assertFalse(m.go())
            m.clock-=run.CFG["gpu_wait_seconds"]+1
            with self.assertRaises(run.Switch):
                m()
            self.assertFalse(m.active)
        with patch.object(m,"temperature",side_effect=[83,82,80,79]),patch.object(run.time,"sleep") as wait:
            m.check_cpu()
            self.assertEqual(wait.call_count,2)

    def test_strict_threshold(self):
        a=Detector.__new__(Detector)
        a.name="R"
        a.device="cpu"
        a.t={"R_response":0.25,"R_joint":2.0}
        a.score=Mock(return_value={k:torch.tensor([v]) for k,v in
              dict(pred=0,after=1,state=.5,residual=1.5,response=.5,joint=2.).items()})
        v=np.zeros((1,1,128,128),dtype=np.float32)
        out=a(v)
        self.assertTrue(out["response"]["alarm"])
        self.assertFalse(out["joint"]["alarm"])
        with self.assertRaises(ValueError):
            a(np.repeat(v,2,axis=0))


if __name__=="__main__":
    unittest.main()
