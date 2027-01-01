# 单张幅度图的细节旋转与检测

[完整结果和机制](结果.md) · [假设、停止条件与运行记录](实验记录.md) · [可切换攻击和读法的本地报告](../../outputs/20270101_正常图等密度路径预检/对比/不用扩散模型的单图检测.html)

## 单图调用

在 F 盘项目根目录和 cv_env 下使用已有的正常图参数。输入 x 须为按项目规则处理的 MSTAR 线性幅度图，float32，CUDA，形状 B×1×128×128，范围 [0,1]。调用只读取原分类器、冻结的正常统计量和校准文件，不加载受扰样本。

```python
import sys
import torch

sys.path.insert(0, "research/r099_orbit_rank")
from probe99 import OrbitProbe

detector = OrbitProbe(mode="scaled", positions=3)
with torch.inference_mode():
    result = detector(x)
    original_prediction = result["pred"]
    score = result["score"]
    alarm = result["alarm"]
```

可选 direct、scaled、flow 分别对原始余弦系数、按正常图逐项标准化的系数、可逆网络编码的坐标转动。positions 为 2、3 或 21，包含原图。2 读起点到第一步的全差，3 读起点到正反一步和原点均值的距离，21 读起点到整个循环均值的距离。每个读法都使用独立校准线。位置数不能在推理期间混用阈值。

每个 4×4 块有 16 个正交余弦系数，序号从 0 开始。保留横纵至少一个序号小于 2 的 12 个数，对 (2,2) 和 (2,3)、(3,2) 和 (3,3) 各组成一对。每对取 1 到 20 之间的固定整数 w，第 k 个位置旋转 360×((kw) mod 21)/21 度。速度表用协议种子 9901 在模型初始化时确定，同一张图重复运行不会重抽。不同位置可直接从原图算出。每对可有短于 21 的周期，组合后覆盖整个循环。限幅只用于分类器输入，不在限幅图上反复变换。

本实验通过冻结的正常组数据和分类器调用链加载。分类器的离散预测决定车型中心。forward 保留连续分支的梯度，离散分支只在预测类别不变的区间内可微。自检不构成针对检测器的攻击测试。

## 实验复查

数据版本 mstar_soc_linear_v1_20261214，ResNet18 权重 SHA-256 为 75ded973368d3042dab08e7bd4ac5d0d68e37cdfd6624d24ac0b136a7f58d894。使用本机已有的 r091 评价清单、r093 输入校验和 r098 冻结正常图权重。参考清单与父实验文件的哈希在协议内。若恢复归档，应恢复对应版本的完整文件。重训产生的文件哈希可能不同，须视为新实验，不能覆盖已锁定的结果。既有输出可直接执行报告、审计或自检。新运行在空的相应输出目录中按顺序进行，已冻结的阶段拒绝重复写入。

```powershell
python -X utf8 research/r097_phase_path/fit97.py
python -X utf8 research/r097_phase_path/run97.py calibrate
python -X utf8 research/r097_phase_path/run97.py evaluate
python -X utf8 research/r097_phase_path/run97.py report
```

接着按 [r098 的说明](../r098_conservative_path/README.md) 生成固定角度网络和无网络的对照，再执行闭合路径及离线消融。

```powershell
python -X utf8 research/r099_orbit_rank/run99.py calibrate
python -X utf8 research/r099_orbit_rank/run99.py evaluate
python -X utf8 research/r099_orbit_rank/run99.py report
python -X utf8 research/r099_orbit_rank/analyze99.py r097 r098 r099
python -X utf8 research/r099_orbit_rank/ablate99.py calibrate
python -X utf8 research/r099_orbit_rank/ablate99.py evaluate
python -X utf8 research/r099_orbit_rank/ablate99.py report
python -X utf8 research/r099_orbit_rank/probe99.py test
python -X utf8 research/r099_orbit_rank/probe99.py replay
python -X utf8 research/r099_orbit_rank/byte99.py source
python -X utf8 research/r099_orbit_rank/byte99.py test
python -X utf8 research/r099_orbit_rank/byte99.py report
python -X utf8 research/r099_orbit_rank/geometry99.py
python -X utf8 research/r099_orbit_rank/audit99.py
python -X utf8 research/r099_orbit_rank/hard99.py
python -X utf8 research/r099_orbit_rank/figure99.py
python -X utf8 research/r099_orbit_rank/publish99.py
```

输出根目录为 outputs/20270101_频谱相位变化与特征响应、outputs/20270101_正常图等密度路径预检 和 outputs/20270101_闭合路径上的单图排序检验。每个方法的锁定列名见 lock.json，逐攻击与汇总见 metrics.csv 和 summary.csv，普通干扰见 normal.csv，配对场景重抽见 intervals.csv。r099 无网络消融的报告还包含父实验四个已冻结读数，供相同底图比较。r098/交叉消融 与 r099/无网络消融 为事后简化对照。原始 agreement.csv、explain.csv 中的全程预测一致性以对应父路径的全部观察为准。精确到指定位置的统计分别见 r098 的交叉消融/subsets.csv、r099 的无网络消融/取整对照/summary.csv 和无网络消融/方向分析/correction.csv。

时间顺序不用于主读数。对称性检验的理论界限不适用于这批真实图像，现场始终用 17° 正常校准组给出的阈值。门限、训练与评测范围见 [实验记录](实验记录.md)。
