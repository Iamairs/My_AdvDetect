# 研究方向索引

每个目录对应一个研究问题，不对应一次改参数。目录建议 `r001_简短英文名称`。

| 编号 | 问题 | 状态 | 结果位置 |
|---|---|---|---|
| r000_template | 新方向的记录与代码模板 | 模板，尚未实验 | 无 |
| r001_lr_innovation | LR残差条件建模 | 独立探索实现 | `docs/methods/lr_innovation/` |
| r002_shared_reference | 跨层共同参照约束 | CIFAR-10机制验证 | `docs/methods/shared_reference/`、`docs/studies/mechanisms/` |
| r003_evidence_intervention | 类别证据对照干预 | CIFAR-10机制验证 | `docs/methods/evidence_intervention/`、`docs/studies/mechanisms/` |
| r004_bypass_diagnosis | 16例联合绕过的逐图诊断 | 开发集探索 | `docs/studies/bypass_diagnosis/` |
| r005_layer_contribution | 中间层、共享权重与空间消融 | 38版本开发集验证 | `docs/studies/layer_contribution/` |
| r006_witness_geometry | 位移与错误类参考重构 | 既有见证几何诊断 | `docs/studies/witness_geometry/` |
| r007_saliency_evidence | 显著幅度与空间统计 | 普通提升、联合16图全部失败 | `docs/methods/saliency_evidence/` |
| r008_robust_anchor | 独立鲁棒语义参照 | 16图全9目标与独立审计完成，融合无增益 | `docs/methods/robust_anchor/` |
| r009_robust_support | 鲁棒表示的类条件支持 | 完整开发PGD/APGD/Square及审计完成，密度无独立增益 | `docs/methods/robust_support/` |
| r010_conditional_innovation | 鲁棒表示条件下的输出创新量 | 共享/输入相关残差已否证；工程组合独立64图及同误报复验完成 | `docs/methods/conditional_innovation/`、`docs/methods/reference_confidence/` |
| r011_single_model_directions | 单网络候选条件与依据复核 | 128张开发图局部一致性诊断及CPU重放；尚无新检测器 | `docs/studies/single_model_directions/` |
| r012_verified_code_evidence | 对错误类别的部分可靠判断覆盖 | 候选设计及有限输出空间核对；未训练图像模型 | `docs/methods/verified_code_evidence/` |
| r015_sar_benchmark | MSTAR攻击、基线、CSRD与自适应统一评价 | [入口与复现边界](r015_sar_benchmark/README.md) | `docs/studies/sar_benchmark/` |
| r016_sar_attack_reproduction | SAR攻击作者代码核验与新版MSTAR复评 | [入口与边界](r016_sar_attack_reproduction/README.md) | `docs/studies/sar_attacks/` |
| r019_eps_ad | EPS-AD 的 MSTAR score、EPS 与深核适配 | 代码已完成，尚未运行实验 | `docs/methods/eps_ad/` |
| r047_single_image | 单图方向导数与采样周期 | ResNet18 八项检出 4.01%、11.65%，停止扩展 | [实验记录](r047_single_image/实验记录.md) |
| r054_history_review | 历史检测分数与自然错分、未见车辆的同图对照 | 只读重算与场景配对复核 | [实验记录](r054_history_review/实验记录.md)、[研究回顾](../docs/studies/对抗检测研究回顾.md) |
| r055_layer_support | 双模型类别得分与决策稳定性 | 主配对八项检出 97.38%，外部网络迁移前六项约四成 | [实验记录](r055_layer_support/实验记录.md)、[毕设方案](../docs/studies/双模型类别得分与对抗检测.md) |
| r056_dynamic_stability | DSS 动态稳定性检测在 MSTAR ResNet18 上的适配 | 比较不同距离、修复轮次和未见攻击，双范数五类混训的八项平均检出 60.37% | [实验记录](r056_dynamic_stability/实验记录.md)、[运行说明](r056_dynamic_stability/运行说明.md) |
| r057_masked_feature_prediction | 从单图上下文预测隐藏区域的 Layer2 特征 | 统一为 40 张普通图误报时，预测误差、回填后的分类变化和跨层回归分别检出 52.84%、39.82%、76.61% | [实验记录](r057_masked_feature_prediction/实验记录.md)、[运行说明](r057_masked_feature_prediction/运行说明.md) |
| r061_content_match | 扰动与图像的对应关系能否用于单图检测 | 交换监督降低模拟噪声误报，VGG19 来源迁移样本仅检出 5.56%，停止扩大 | [结果与结论](r061_content_match/结果与结论.md)、[实验记录](r061_content_match/实验记录.md) |


通过导入 `advdetect` 复用数据、模型、攻击和评价；不复制公共代码。
参数变化写在配置中，机制变化才拆方向。保留失败结果与必要对照。
稳定后将算法移到 `src/advdetect/detectors/proposed/`，在工厂中增加显式入口。

`mechanisms/`是两方法及后续研究共用的数据划分、骨干视图和联合攻击协议。其Python位置及rXXX算法位置保持稳定，因为已有检查点/审计记录绑定这些文件的哈希。方法参数放在各自`configs/detectors/proposed/<方法>/`；组合实验入口位于`scripts/studies/mechanisms/`。研究数值与绘图依赖见`requirements/research.txt`。
