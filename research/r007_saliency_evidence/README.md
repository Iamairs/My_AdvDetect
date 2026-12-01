# R007 显著证据统计

ML-SAFE启发的研究适配，不是论文复现。`detector.py`实现多层有符号CAM的幅度/空间统计与监督小头；`legacy_lr.py`限定指定旧LR资产并核验历史逐点前向等价，不放宽公共加载器。

- 参数：`configs/experiments/studies/saliency_evidence/cifar10_pilot.yaml`
- 运行：`python scripts/studies/saliency_evidence/run_saliency_evidence.py`
- 独立核验：`python scripts/studies/saliency_evidence/audit_saliency_evidence.py --run-dir <本机运行目录>`
- 讲解与结果：`docs/methods/saliency_evidence/`

普通PGD有大幅收益，但16图联合攻击全部绕过；保留为失败对照，不能据普通AUC宣称鲁棒。
