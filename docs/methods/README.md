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
| DSS MSTAR 适配 | [实验记录](../../research/r056_dynamic_stability/实验记录.md)、[运行说明](../../research/r056_dynamic_stability/运行说明.md) | [训练参数](../../research/r056_dynamic_stability/protocol.yaml)、[评价参数](../../research/r056_dynamic_stability/evaluation.yaml) | [逐轮检测](../../src/advdetect/detectors/baselines/dss.py)、[部分卷积修复](../../src/advdetect/detectors/baselines/dss_repair.py) |

两方法联合P0/P1、后续消融和诊断见[研究实验索引](../studies/README.md)。方法文档不与跨方法研究报告混放。

## 论文实验资产清单（2026-12-08）

### 检测器和已有结果

`run.py` 的通用工厂当前注册 MSP、LR、JAD。MSTAR 五骨干对比通过独立评价入口运行，CSRD 的选层和特征表征实验另有研究入口。 [通用工厂](../../src/advdetect/detectors/factory.py) · [MSTAR 评价入口](../../scripts/studies/sar_benchmark/evaluate_detectors.py)

| 方法 | 实际用什么判异常 | 已有实验和可引用范围 |
|---|---|---|
| **CSRD** | 从预测类别的正常参考图中，用同一组非负权重拟合多个特征层，取最小拟合代价 | 本文方法。MSTAR v3 五骨干均有原版结果，CIFAR-10 和 CIFAR-100 有独立实验记录。 [核心实现](../../research/r002_shared_reference/detector.py) |
| **MSP** | 最大 softmax 概率越低，异常分数越高 | MSTAR v3 五骨干，置信度基线。 [实现](../../src/advdetect/detectors/baselines/msp.py) |
| **ED** | 用分类输出的能量分数衡量异常 | MSTAR v3 五骨干，输出分数基线。 [实现](../../src/advdetect/detectors/baselines/sar.py) |
| **FS** | 比较位深压缩、中值滤波前后的预测概率差 | MSTAR v3 五骨干，单通道适配。 [实现](../../src/advdetect/detectors/baselines/sar.py) |
| **LID** | 估计各层的局部内在维数，再用逻辑回归合并 | MSTAR v3 五骨干，拟合用到训练侧生成的带标签扰动样本。 [实现](../../src/advdetect/detectors/baselines/sar.py) |
| **MD** | 用到各类别中心的最小马氏距离衡量偏离，再汇总各层 | MSTAR v3 五骨干，采用正常训练特征、收缩协方差和分层距离缩放。 [实现](../../src/advdetect/detectors/baselines/sar.py) |
| **LR** | 用中间层特征预测分类头之前的特征，再看回归误差 | MSTAR v3 五骨干，另有 CIFAR-10/100 适配与结果。 [实现](../../src/advdetect/detectors/baselines/lr.py) · [复现边界](lr/lr_reproduction.md) |
| **DoFA** | 逐块遮挡图像，统计特征响应的四分位距，再由逻辑回归打分 | MSTAR v3 五骨干，窗口参数采用有范围限制的 NSGA-II 搜索，拟合用到训练侧带标签扰动样本。 [实现](../../research/r015_sar_benchmark/dofa.py) |
| **JAD** | 比较 JPEG 前后深层与浅层的特征变化，比值越大越可疑 | MSTAR v3 五骨干，使用现有常规分类器上的检测模块。 [实现](../../src/advdetect/detectors/proposed/jad.py) |
| **RLT** | 组合跨层特征重构误差 RT 与输入变换引起的输出变化 LT | 已用作者代码适配 MSTAR v3 的 ResNet18，RT、LT 与组合分别有结果。 [适配实现](../../research/r026_paper_detectors/mstar_rlt.py) |
| **AVCD 分数** | 浅层通道最大激活在高斯混合模型下的负对数似然 | DDAP 的评分部件，已在五骨干上单独评价输入图。 [适配边界与结果](../studies/paper_detectors/实验记录.md) |
| **EPS-AD** | 用 Score-SDE 构造扰动敏感表征，再以深核打分 | MSTAR 单通道适配代码和配置已落地，暂无可引用的训练和评价结果。 [适配说明](eps_ad/研究设计.md) |

原版 CSRD 与 MSP、ED、FS、LID、MD、LR、DoFA 的五骨干结果覆盖相同四类标准条件。JAD 可按相同缓存接入主对照。RLT 可单列 ResNet18，AVCD 可用于讨论单一评分部件的作用。 [前三个骨干结果](../../outputs/mstar_detector_comparison/20261201_222358_mstar-detectors_54466a/metrics.csv) · [Swin-T](../../outputs/mstar_detector_comparison/20261204_222637_mstar-detectors_9099c0/metrics.csv) · [VGG19](../../outputs/mstar_detector_comparison/20261204_230224_mstar-detectors_6d59c3/metrics.csv) · [补充方法实验记录](../studies/paper_detectors/实验记录.md)

CSRD 的固定层、自动选层、随机层、浅层空间表示、参考数量和方位匹配均为同一方法的配置或消融。LR、SNS、DDAP、Hidden State Variability 与 Head2Toe 作为选层规则接入 CSRD 时，表格仍归入 CSRD 的选层对照。 [全局选层](../studies/csrd_global_benchmark/实验记录.md) · [空间特征与维数](../studies/csrd_anchor_improvements/实验记录.md) · [论文选层规则迁移](../studies/paper_layer_selection/实验记录.md) · [参考匹配配置](../../configs/experiments/studies/aspect_reference/mstar_v3.yaml)

另有 LR Innovation、类别证据对照干预、显著证据统计、鲁棒语义参照、鲁棒类条件支持、条件创新量、鲁棒参照加输出幅度、温和探针响应等可运行的研究原型。CSRD_RA、CSRD_QF 和 RA_Confidence 有历史 MSTAR 对照。引用这些结果时应注明其开发划分、数据版本、额外参照模型和证据边界。 [研究方向索引](../../research/README.md) · [鲁棒参照与融合实验](../studies/sar_benchmark/结果与结论.md) · [探针响应实验](../studies/sar_layer_fusion/README.md)

### 分类器权重

MSTAR 主实验统一使用平方根幅度 v3、单通道 128×128 切片和 2,425 张官方测试图。表中准确率由标准缓存的干净预测计算。权重位于 [`checkpoints/classifiers/mstar/`](../../checkpoints/classifiers/mstar/)，五种主实验权重的 SHA-256 均与缓存清单相符。 [数据版本说明](../studies/mstar_data_integrity/平方根幅度数据与分类器.md) · [分类器配置](../../configs/models/mstar/)

| 数据集 | 分类器 | 本机权重文件 | 正常测试准确率或用途 |
|---|---|---|---:|
| MSTAR v3 | ResNet18 | `mstar_resnet18_20261201_173015_best.pt` | 98.56%（2,390/2,425） |
| MSTAR v3 | MobileNetV1 | `mstar_mobilenet_v1_20261201_195113_best.pt` | 98.23%（2,382/2,425） |
| MSTAR v3 | ViT-Tiny/16 | `mstar_vit_tiny_patch16_20261201_203107_best.pt` | 90.47%（2,194/2,425） |
| MSTAR v3 | Swin-T | `mstar_swin_t_20261204_211318_best.pt` | 89.65%（2,174/2,425） |
| MSTAR v3 | VGG19 | `mstar_vgg19_20261204_213144_best.pt` | 96.54%（2,341/2,425） |
| MSTAR v3 | AConvNet | `mstar_aconvnet_20261201_194623_best.pt` | 权重在本机，暂无统一攻击缓存 |
| MSTAR v3 | AConvNet-GAP128 | `mstar_aconvnet_gap128_20261201_204116_best.pt` | 权重在本机，暂无统一攻击缓存 |
| MSTAR v3 | 早期 ResNet18 | `mstar_resnet18_20261109_130403_best.pt` | 88.74%（2,152/2,425），绑定历史 SAR 专项缓存 |
| CIFAR-10 | CIFAR ResNet18 | `cifar10_resnet18.pt` | 95.71%（9,571/10,000），原生 32×32 |
| CIFAR-100 | timm ResNet50 | `cifar100_timm_resnet50.pt` | 83.98%（8,398/10,000），ImageNet 初始化后微调，模型端输入 224×224 |

CIFAR 权重在 [`checkpoints/classifiers/`](../../checkpoints/classifiers/)。另有研究用途的 Sehwag2021 CIFAR-10 与 Rice2020 CIFAR-100 鲁棒 ResNet18 参照权重，以及原生 32×32 的 JAD Default ResNet50 历史权重。JAD 的谱损失 `ours/seed_000.pt` 在本机当前目录未找到。 [CIFAR-10 全量记录](../studies/layer_contribution/CIFAR10_ResNet18_全量测试结果报告_20261104.md) · [CIFAR-100 分类器记录](lr/实验记录.md) · [参照权重](../../checkpoints/anchors/) · [JAD 历史实验](jad/实验记录.md)

### 攻击缓存

本机核对了 MSTAR 标准及扩展批次的 38 份清单，每组都存在 `adv_images.npy` 和 `scores.npz`，每组 2,425 张。表中组数按“分类器 × 攻击条件”统计。 [MSTAR 缓存根目录](../../outputs/mstar_standard_attacks/)

| 批次 | 覆盖分类器 | 缓存条件 | 组数 |
|---|---|---|---:|
| [2026-12-01 标准批次](../../outputs/mstar_standard_attacks/20261201_213617_mstar-standard-attacks_560392/) | ResNet18、MobileNetV1、ViT-Tiny/16 | PGD、AutoAttack，各 4/255 和 8/255 | 12 |
| [2026-12-04 Swin-T](../../outputs/mstar_standard_attacks/20261204_214837_mstar-standard-attacks_4565e5/) | Swin-T | 同上 | 4 |
| [2026-12-04 VGG19](../../outputs/mstar_standard_attacks/20261204_224330_mstar-standard-attacks_2d2619/) | VGG19 | 同上 | 4 |
| [2026-12-04 扩展批次](../../outputs/mstar_standard_attacks/20261204_224944_mstar-standard-attacks_e26454/) | ResNet18、MobileNetV1、ViT-Tiny/16 | FGSM、BIM 各 4/255 和 8/255，另有 CW、DeepFool | 18 |

扩展批次与标准批次的 ResNet18 图像 ID、标签和权重哈希一致，但有 1 张图的缓存干净预测不同（2,389 对 2,390 张正确）。跨批次汇总攻击成功样本时应先统一正常预测口径。扩展批次这里核对的是缓存覆盖，已核对的五骨干检测主表对应 PGD / AutoAttack 四个条件。

| 专项或历史缓存 | 实际存放位置与用途 |
|---|---|
| MSTAR v3 SAR 专项 | 早期 ResNet18 的 100 图批次保留 PGD8、SMGAA1/3、SRAW10/400 及零位移对照 SRAW0；另有 SRAW 敏感性和匹配重采样对照。 [100 图批次](../../outputs/sar_attack_reproduction/20261116_181217_sar-attacks_55d5e4/) · [敏感性批次](../../outputs/sar_attack_sensitivity/20261116_212425_sar-sensitivity_703fa2/) |
| CIFAR-10 全量 | 本机有 PGD 和 AutoAttack 的逐图评价文件，每种覆盖 10,000 个测试 ID，预算 8/255。 [全量运行目录](../../outputs/layer_contribution_full_eval/20261104_001919_layer-contribution-full-test_b87f3b/) |
| CIFAR-100 全量 | 8/255 PGD、AutoAttack 各 10,000 图，归档在 `F:/备份/code/My_AdvDetect/cache/attacks/` 下，完整流式缓存目录分别以 `bc8a15a4`、`02675150` 开头。已查看完成清单；本机通用 `cache/attacks/` 当前为空。 [LR 全量记录](lr/实验记录.md) |
| CIFAR-100 CSRD 开发实验 | 本机保留 1,000 图开发实验的 PGD、AutoAttack 相关产物。 [PGD 运行](../../outputs/mechanisms/20261104_011436_mechanisms-run_720ef7/) · [AutoAttack 运行](../../outputs/mechanisms/20261104_014115_mechanisms-cifar100-shared-autoattack_e23489/) |

优先用 MSTAR v3 的五骨干、四标准条件做横向主表。若主文使用调过层位或维数的 CSRD，需在同一划分下重评分对照。记录 AUROC 时注明正样本口径为成功错判样本还是全部缓存输出，并分别报告固定校准阈值的测试误报和低误报 ROC 工作点。旧 MSTAR 切片、不同权重的专项缓存和 CIFAR 开发结果各自沿用原实验口径。 [标准及补充方法实验协议](../studies/paper_detectors/实验记录.md)
