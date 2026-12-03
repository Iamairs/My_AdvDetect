# 方法文档索引

| 方法 | 文档 | 参数 | 实现 |
|---|---|---|---|
| LR基线 | [论文与适配边界](lr/lr_reproduction.md)、[实验记录](lr/实验记录.md) | `configs/detectors/baselines/lr/` | `src/advdetect/detectors/baselines/lr.py` |
| MSP基线 | 最大softmax置信度，稳定入口`run.py` | `configs/detectors/baselines/msp/` | `src/advdetect/detectors/baselines/msp.py` |
| JAD迁移 | [实验记录](jad/实验记录.md) | `configs/detectors/proposed/jad/` | `src/advdetect/detectors/proposed/jad.py` |
| LR Innovation | [实验记录](lr_innovation/实验记录.md) | `configs/detectors/proposed/lr_innovation/` | `research/r001_lr_innovation/` |
| 跨层共同参照 | [设计](shared_reference/方案一_跨层共同参照约束.md) | `configs/detectors/proposed/shared_reference/` | `research/r002_shared_reference/` |
| 类别证据对照干预 | [设计](evidence_intervention/方案二_类别证据对照干预.md) | `configs/detectors/proposed/evidence_intervention/` | `research/r003_evidence_intervention/` |
| 显著证据统计 | [论文解读](saliency_evidence/宫羽欣检测章节_解读与研究设计.md)、[失败记录](saliency_evidence/实验记录.md) | `configs/experiments/studies/saliency_evidence/` | `research/r007_saliency_evidence/` |
| 鲁棒语义参照 | [实验记录与资源归因](robust_anchor/实验记录.md) | `configs/experiments/studies/robust_anchor/` | `research/r008_robust_anchor/` |
| 鲁棒类条件支持 | [设计](robust_support/研究设计.md)、[实验记录](robust_support/实验记录.md) | `configs/experiments/studies/robust_support/` | `research/r009_robust_support/` |
| 条件创新量 | [设计](conditional_innovation/研究设计.md)、[实验记录](conditional_innovation/实验记录.md) | `configs/experiments/studies/conditional_innovation/` | `research/r010_conditional_innovation/` |
| 鲁棒参照＋输出幅度工程组合 | [设计与使用](reference_confidence/研究设计.md)、[实验记录](reference_confidence/实验记录.md) | `configs/detectors/proposed/reference_confidence/`、`configs/experiments/methods/reference_confidence/` | `src/advdetect/detectors/proposed/reference_confidence.py` |
| 类条件局部证据匹配 | [详细研究设计](local_evidence_matching/研究设计.md)、[设计与实验记录](local_evidence_matching/实验记录.md) | 设计阶段，尚无可执行配置 | 尚未实现；建议独立研究目录，见设计文档 |
| 部分可靠编码证据（候选） | [研究设计与成立条件](verified_code_evidence/研究设计.md)、[组合检查记录](verified_code_evidence/实验记录.md) | `configs/experiments/methods/verified_code_evidence/` | `research/r012_verified_code_evidence/`；仅组合条件核对，无图像模型 |
| EPS-AD MSTAR 适配 | [研究设计](eps_ad/研究设计.md) | `configs/experiments/methods/eps_ad/` | `research/r019_eps_ad/` |

两方法联合P0/P1、后续消融和诊断见[研究实验索引](../studies/README.md)。方法文档不与跨方法研究报告混放。
