# 研究实验索引

[单张 SAR 图像的六种主动干预检测](20261229_主动干预检测/检测报告.html) 对照预测类马氏距离与条件重采样，按攻击方法和样本来源比较检出率、AUROC 和普通图误报。网页支持离线阅读和 CSV 导出。[实验记录](../../research/r071_active_probes/实验记录.md)和[实现说明](../../research/r071_active_probes/README.md)列出适用范围与复核方式。

[分类得分变了这么多，哪些区域应该起作用？](单图分类依据的区域分配.md) 结合净化过程与单图检测，用已知的分类总变化预测局部影响。[24 张普通图复核](../../research/r062_normal_allocation/实验记录.md)支持逐格近似相加，按本图亮度分配未稳定超过其他场景的平均权重。新网络尚未训练。

[从对抗净化论文里找单张 SAR 图像的检测依据](从对抗净化论文提取单图检测思路.md) 从 45 篇论文中选出三个可单独验证的思路。[方案一预检](../../research/r061_content_match/结果与结论.md)中，交换监督降低普通噪声误报，未能改善单图迁移检出。

[单张 SAR 幅度图的对抗检测，十篇值得改进的论文](单图SAR对抗检测值得改进的十篇论文.md) 从 43 篇论文里筛选可用于网络设计的做法，列出原文依据、项目反例和建议对照。

[双模型类别得分与对抗检测](双模型类别得分与对抗检测.md) 用同一张图的两组类别得分解释高置信度同错、模型分歧和迁移漏检。逐项结果与复算入口见 [r055](../../research/r055_layer_support/实验记录.md)。

[对抗检测研究回顾](对抗检测研究回顾.md) 归纳 CIFAR、MSTAR、共同参考、方位与单图检测的主要结果。各方法在同一批图上的排序和报警差异见[历史分数复核](../../research/r054_history_review/实验记录.md)。

> MSTAR 早期矩形切片存在解码错误，旧版性能结论停用，CIFAR 实验不受影响。2026 年 11 月 9 日[修复几何错误](mstar_data_integrity/修复说明.md)后，先后使用[平方根幅度 v3](mstar_data_integrity/平方根幅度数据与分类器.md)和[线性幅度版](mstar_data_integrity/线性与平方根对照实验.md)。引用结果时请标明版本。

| 研究问题 | 报告 | 实验记录 |
|---|---|---|
| 两方法P0/P1 | [实现与结果](mechanisms/两个方案_P0_P1实现与结果.md) | [记录](mechanisms/实验记录.md) |
| 中期答辩：方案一跨层共同参照 | [答辩README](mechanisms/中期答辩_README_方案一.md) | [迁移实验记录](mechanisms/方案一_CIFAR100_ResNet50迁移实验_20261104.md) |
| 16例联合绕过 | [诊断与验证](bypass_diagnosis/16组联合绕过_诊断与实验验证.md) | [记录](bypass_diagnosis/实验记录.md) |
| 中间层、共享约束、空间位置 | [消融结果](layer_contribution/中间层贡献_消融实验与结论.md) | [记录](layer_contribution/实验记录.md) |
| 成功见证的特征位移/错误类重构 | [解读](witness_geometry/成功见证_特征位移与错误类重构.md) | [记录](witness_geometry/实验记录.md) |
| 无参照网络的简洁检测路线 | [调研与选型](single_model_directions/无参照网络_简洁路线调研.md) | 仅文献调研，尚未实验 |
| 单张 SAR 图像中超出置信度的检测证据 | [用正常图的导数训练检测器、检验网络采样周期](single_model_directions/单图检测的两个待验证假设.md) | [ResNet18 八项初测](../../research/r047_single_image/实验记录.md)，两种方法均未超过同层马氏距离 |
| 自适应评价证据与候选机制 | [方法对比与机制筛选](single_model_directions/自适应评价_方法对比与机制筛选.md) | 13种方法/框架的文献核查，尚未复现 |
| 拒绝出口推荐的依据与必要条件 | [依据复核](single_model_directions/拒绝出口推荐_依据复核.md) | [局部一致性检查](single_model_directions/实验记录.md) |
| SAR灰度图跨层组合候选 | [LR解释与方案审核](sar_layer_fusion/方案审核.md) | [文献与设计记录](sar_layer_fusion/实验记录.md) |
| 温和探针跨阶段响应原型 | [实现说明](sar_layer_fusion/README.md) | V1/V2/V3正常性、标准攻击及自适应诊断；未通过有效性门槛 |
| MSTAR统一攻击与检测比较 | [实施方案](sar_benchmark/实施方案.md) | [实现、复现边界与实验记录](sar_benchmark/实验记录.md) |
| SAR攻击作者代码核验与论文对照 | [入口与边界](sar_attacks/README.md) | [2026-11-16对照报告](sar_attacks/复现与论文对照_20261116.md)、[参数敏感性探索](sar_attacks/参数敏感性与改进探索_20261116.md) |
| MSTAR平方根幅度与分类器 | [新版结果](mstar_data_integrity/平方根幅度数据与分类器.md) | 全量数据审计与分类器公共接口复核 |
| MSTAR数据完整性与版本更正 | [修复说明](mstar_data_integrity/修复说明.md) | 全5172张原始幅度/MAT/PNG精确核对，旧MSTAR结果停用 |

对应脚本在 `scripts/studies/<研究问题>/`，配置在 `configs/experiments/studies/<研究问题>/`，测试在 `tests/studies/<研究问题>/`。完整数值、图和候选保留在各自被忽略的 `outputs/<研究问题>/`，不提交运行产物。
