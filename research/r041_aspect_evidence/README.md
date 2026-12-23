# 方位法与同图平移对照

先读[本轮问题与结论](本轮问题与结论.md)，实验顺序和未支持的假设见[实验记录](实验记录.md)。本目录独立于项目默认检测器。研究只读取现有模型和缓存，校准时不使用攻击图。研究过程中已查看过旧缓存的结果，按探索性实验解释。

## 输入和运行环境

- 主配置 [protocol.yaml](protocol.yaml) 指向 r040 冻结特征、线性幅度 MSTAR 以及补充条件的清单。模型、图像、旧分数和本轮输出均不随仓库分发。需要保留对应版本的本地目录、文件名与校验值。
- [extension.yaml](extension.yaml) 指定额外车辆的源目录。[replication.yaml](replication.yaml) 另列平方根幅度的两个分类器。[comparators.yaml](comparators.yaml) 指定旧方法的分数来源。旧清单中包含本机绝对路径。
- 使用 Python 3.11 或更高版本及项目中的 PyTorch、NumPy、pandas、PyYAML、SciPy、scikit-learn、Pillow、Matplotlib 与 threadpoolctl。模型前向和计时使用本机 cv_env。所有脚本以本文件所在目录查找配置。示例从项目根目录运行。

## 复查已有结果

```powershell
python -B -X utf8 research/r041_aspect_evidence/audit_results.py
```

该命令读取已经导出的每折参数和十三视图独立测量，检查场景不重合、各组计数、AUROC 与 5% 误报上限下的检出率。只更新 result_audit.csv。主表采用原有顺序推理结果。分析中的“原版”在 CSV 内对应 original，五视图对应 self_consensus，CSRD 是独立对照。

## 按依赖顺序重新计算

下面的各项均是本目录中的脚本，按列出顺序运行会更新本轮输出。已有结果仅需复查时，无需重算。提取额外车辆和十三视图需要完整本地缓存。

| 阶段 | 依次执行的脚本 |
|---|---|
| 原始测量与方位对照 | prepare.py、signals.py、evaluate.py、decision.py、self_reference.py |
| 机制与配对 | mechanism.py、angle_audit.py、paired_response.py、response_structure.py、exchange.py、strata.py、uncertainty.py |
| 额外车辆与普通处理 | stress_inputs.py、stress.py、decision.py --stress、self_reference.py --stress、axis_features.py、axis.py、paired_vehicle.py、conditional.py、angular_contrast.py |
| 其他分类器、批量及历史方法 | replication.py、replay.py、batch_check.py、batch_validation.py、comparators.py |
| 位置与步长 | extract_orbit.py、orbit_analysis.py、location.py |
| 复查和画图 | export.py、runtime.py --check-only、runtime.py --time-only、audit_results.py、figures.py |

计时需在其他 GPU 计算结束后单独运行。参数导出到本轮本机输出的 heads 目录。每个模型的三套参数分别对应三个评价折，各折的尺度、阈值来自另外两个不重合的正常折。它们不代表三次独立训练。图像和指标文件索引见[报告第 11 节](本轮问题与结论.md)。

## 读表注意事项

- self.csv 和 comparators.csv 的 CW、DeepFool 分母不同。前者按本轮推理结果，后者要求本轮和旧归档同时判为攻击成功。
- location_pairs.csv 只比较正常切片在平移前后均判对、扰动切片在平移前后均判错的同一批样本。其中 fp_before 和 fp_after 以各自条件下的所有正常图为分母。location.csv 的 shifted 组只要求原正常图判对、移动后的扰动图判错。
- 先按模型和条件计算比例，汇总时取等权平均。逐图增减和分母按次数相加。主表的 tpr 用独立正常图校准，tpr5 是用评价集扫 ROC 的诊断量。
- 本轮没有针对新检测器重做自适应评测。不能把历史缓存的迁移结果当成新检测器的安全保证。
