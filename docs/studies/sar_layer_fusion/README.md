> **MSTAR 数据更正（2026-11-09）：**本文涉及旧版MSTAR数据的性能结果暂停使用；矩形切片解码已修复，旧模型和攻击缓存需重建。CIFAR结果不受此次错误影响。当前状态见[修复说明](../mstar_data_integrity/修复说明.md)。

# 温和探针跨阶段响应研究

当前实现是探索性研究代码，独立于原始 LR 检测器。它尚未通过跨划分 clean-FPR 门槛，不能作为有效检测算法或论文复现结果引用。

V1/V2/V3/V5 的分数、模型权重、配置快照、分割索引和逐样本输出位于被忽略的 `outputs/sar_layer_fusion/`。V5 双向交叉探针在 MSTAR 的标准 PGD 开发子集上有初步分离，但在 CIFAR-10 上很弱，且两域的联合自适应 PGD 均可高比例绕过；因此仍是未通过门槛的探索原型，不进入 ResNet50 验证。设计变更、数值结果、停止理由和评估限制见 [实验记录](实验记录.md)；设计来源和否证标准见 [方案审核](方案审核.md)。

当前主入口：

```powershell
python scripts/studies/sar_layer_fusion/run_probe_response.py --config configs/experiments/studies/sar_layer_fusion/cifar10_probe_response_v3.yaml
python scripts/studies/sar_layer_fusion/run_probe_response.py --config configs/experiments/studies/sar_layer_fusion/mstar_probe_response_v3.yaml
```

攻击诊断入口 `evaluate_probe_response_attacks.py` 支持标准 PGD、标准 AutoAttack，以及联合攻击与检测分数的 adaptive PGD；`split_target_calibration.py` 可从缓存的干净评分中构造不重叠的目标域校准/评价切分。当前源数据已参与探索迭代，所有结果均需标记为探索结果。

V5 独立原型入口：

```powershell
python scripts/studies/sar_layer_fusion/run_cross_probe_response.py --config configs/experiments/studies/sar_layer_fusion/cifar10_cross_probe_v5.yaml
python scripts/studies/sar_layer_fusion/run_cross_probe_response.py --config configs/experiments/studies/sar_layer_fusion/mstar_cross_probe_v5.yaml
```

开发集攻击诊断可用 `evaluate_saved_cross_probe_attack.py` 对已保存的配对攻击张量重评分，或用 `evaluate_cross_probe_adaptive_pgd.py <运行目录> --limit 128 --steps 20 --split selection` 运行可微联合 PGD。官方测试划分不应再用于方案选择。
