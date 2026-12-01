> **数据质量更正（2026-11-09）：本报告中使用 MSTAR v1 的性能结论暂停使用。** 四类矩形切片的旧解码存在目标割裂，旧模型及攻击缓存须重建。原表格仅保留为历史测量，不能作为修复后 MSTAR 的有效结果。CIFAR 实验不受此次错误影响。详见[修复说明](../mstar_data_integrity/修复说明.md)。

# 方案一：MSTAR / ResNet18 完整攻击评价

## 结论

方案一在 MSTAR 官方 15° 测试集上的普通攻击 AUROC 接近 0.99，但本次固定阈值的 clean FPR 高达 **60.66%**，不能据此称为有效检测。对检测分数进行白盒自适应优化后，**91.15% 的成功攻击绕过阈值**，说明方案一在当前设置下不具备自适应攻击抵抗能力。

| 完整2,425张官方测试图 | 成功攻击数 / clean-correct | clean FPR（全体 / clean-correct） | 成功攻击检测率 | 绕过率 | AUROC |
|---|---:|---:|---:|---:|---:|
| 标准 PGD，L∞ 8/255 | 2,227 / 2,227 | 60.66% / 57.70% | 100% | 0% | 0.9908 |
| 标准 AutoAttack，L∞ 8/255 | 2,227 / 2,227 | 60.66% / 57.70% | 100% | 0% | 0.9890 |
| 自适应 PGD，L∞ 8/255，仅 clean-correct 子集 | 2,227 / 2,227 | 57.70% / 57.70% | 8.85% | **91.15%** | 0.2788 |

阈值为 **0.50752**，仅由与拟合数据分开的160张17°验证图校准，目标FPR 5%，校准集经验FPR为4.375%。它迁移到15°官方测试集后明显失准。高 AUROC 反映普通攻击分数排序较好，不能抵消过高的正常误报，也不能说明自适应安全性。

![MSTAR完整测试集方案一结果](assets/mstar_resnet18_shared_reference_full.png)

## 设置

- 分类器：已纠正 Phoenix 幅度解码后训练的灰度 ResNet18，输入 `[0,1]` 的1×128×128图像，模型内部使用训练集均值/标准差归一化。检查点为 `mstar_resnet18_20261103_011219_best.pt`，SHA-256 `77d5fe19217e7867d5f420348834bc8121255fe9363941a7fce45b5c9f030e9f`；选中第15轮，验证准确率100%，完整15°测试准确率91.84%。攻击前验证了带stage接口和普通前向的logits一致。
- 方案一：在分类器训练子集2,334张正常图上拟合；使用 post-residual/ReLU 的 layer2/3/4 GAP 特征、每层 PCA32、每类64个真实 medoid、层权重各1/3、`eta=0.001`，共享64维 simplex QP。原 LR 及其代码没有修改。
- 数据角色：方案一参考仅来自17°分类器训练子集；阈值来自17° validation 的160张；最终数值在完整官方15° test 2,425张上计算。检测器参考图与校准/评价图在ID上互斥，但参考图属于分类器训练数据；此外160张校准图也包含在曾用于选择第15轮分类器的validation split中。因此并未满足分类器训练/选择与检测阈值校准完全独立。阈值样本少及17°到15°采集角变化都带来风险。
- 攻击：PGD为20步、步长2/255、L∞ 8/255；AutoAttack为standard完整攻击集。自适应PGD仅对2,227张 clean-correct 测试图执行，20步、步长1/255，动态使用当前预测类别及共享QP分数，联合维持分类错误并压低分数；梯度经Danskin/envelope对输入计算，不穿过QP迭代反传。QP攻击中使用300步，最终复核使用2,000步；最大相对 FW gap 为 `2.53e-6`。

## 主要现象

完整测试集中 clean-correct 为2,227/2,425（91.84%）。固定阈值下有1,471/2,425张正常图被拒绝；在 clean-correct 图中也有1,284/2,227张被误报。类别间差异明显：clean FPR 从 T72 的27.04%到 BRDM2 的86.86%。这表明检测分数和17°验证分布在15°测试域之间发生严重偏移。

PGD 与 AutoAttack 都攻击成功全部 clean-correct 图且全部超过检测阈值，因此对应攻击检测率为100%。自适应攻击改变了目标：它同时追求分类错误和分数低于冻结阈值。最终仅197/2,227个成功攻击仍被检出，2,030个低于阈值，绕过率91.15%。因此普通攻击结果与自适应攻击结果并不矛盾：它们针对不同目标优化。

## AutoAttack 缓存复核

AutoAttack 的1,939个已有样本缓存来自此前 MSTAR 运行。补全前核对了分类器 SHA-256、缓存 evaluation ID 清单、原图与标签、`8/255` 预算及像素范围；模型哈希相同，缓存 ID 与其冻结清单完全一致。对剩余486个 test ID 重新运行 standard AutoAttack，按 test ID 合并为完整2,425张，然后用本次方案一权重、2,000步QP重新计算全部攻击分数。AutoAttack 独立补全结果保存在 `outputs/mechanisms/20261104_122346_mechanisms-mstar-shared-autoattack-completion_d6f3f4/autoattack_completion.json`。

## 解释边界

MSTAR官方训练部分以17°俯仰角为训练/验证域，官方测试为15°。分类器本身在训练部分拟合、在包含校准子集的validation上选择checkpoint；方案一参考又取自同一分类器训练部分。当前阈值在160张17°验证图上设定，在15° clean test 上远未保持5% FPR。因此 PGD/AutoAttack 的100%检测率是在严重误报下获得的，不能单独视为可用操作点。自适应攻击说明即使如此，仍能找到大量低分误分类样本。

此外，15°官方测试源此前已用于项目其他方案的探索与诊断。本次属于**完整规模探索性复评**，不是盲测或确认性泛化实验。下一步若要验证该方法，应先用未参与分类器选择的独立17°校准数据，或明确采用独立15°正常校准集；之后锁定阈值，并在新的未触碰评价源重跑全部攻击。不要用本次测试结果继续调层或选阈值。

## 产物

- 主实验：`outputs/mechanisms/20261104_114923_mechanisms-mstar-resnet18-shared-reference_d2ff4c/`
- 完整 AutoAttack 补全及复核：`outputs/mechanisms/20261104_122346_mechanisms-mstar-shared-autoattack-completion_d6f3f4/`
- 配置：`configs/experiments/studies/mechanisms/mstar_resnet18_shared_reference.yaml`
- 入口：`scripts/studies/mechanisms/run_mstar_shared_reference.py`
- AutoAttack 缓存补全入口：`scripts/studies/mechanisms/complete_mstar_shared_autoattack.py`
- 图表：`docs/studies/mechanisms/assets/mstar_resnet18_shared_reference_full.png`
