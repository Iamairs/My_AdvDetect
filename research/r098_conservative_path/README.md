# 可逆局部细节变换

从单张 MSTAR 幅度图构造一对或多对确定性的变化，量原分类器给出的 512 维特征是否随之偏移。场景为冻结的 ResNet18。输入范围为 [0,1]，无需方位角、相邻图、原始干净图或另外训练的分类器。只做第 2 折的单模型预实验。

[本轮与闭合路径的比较](../r099_orbit_rank/结果.md) · [实验记录](实验记录.md) · [图像与特征变化统计图](../../outputs/20270101_正常图等密度路径预检/局部细节变化与检出率.png)

## 原理

把图像按 4×4 分块，逐块正交余弦变换。频率序号从 0 到 3，取 (2,2)、(2,3)、(3,2)、(3,3) 四个系数作为活动量。前两个组成一对，后两个组成另一对。每个块其余 12 个系数保留，包含块的平均亮度。变换结束后只在送给分类器前限幅到 [0,1]，这一步可能改变少量保留系数。这里的旋转发生在两个数字系数构成的平面内，不旋转车辆。

[网络](field98.py)在正常图上拟合四项细节在其他系数给定下的联合分布。每项先按正常图统计量标准化。由保留系数经两层卷积预测四个局部均值和四个局部尺度，减去局部均值、除以局部尺度，再经过四层交替加性耦合。每层保持其中两项，用它们和保留信息预测另两项的平移量。逆变换按相反顺序减去同一个平移量。训练时最小化条件负对数似然，30,784 个参数。可逆网络与扩散模型无关，训练不使用分类器的反向信号。

对变换后的一对数 (a,b)，旋转 90° 得到 (−b,a)，旋转 −90° 得到 (b,−a)。每对平方和不变，局部尺度只取决于保留信息，加性耦合的雅可比行列式为 1。因此限幅前这两个位置的模型条件密度和起点相同。约束只在学到的连续密度中成立。即使密度保持得很好，单张图也可能改判。

用原分类器提取三个位置的末层池化特征。对两张变化图的特征求平均，减去原图特征，按正常图类内协方差算平方马氏长度。校正读法对每张图先减去各自预测车型的正常均值。三个位置同判时校正量恰好抵消。四对读法使用 ±22.5°、±45°、±67.5°、±90° 共八个特征的平均。先平均像素再过分类器的结果差得多。见 [direction98.py](direction98.py) 的事后机制检查。

## 本地运行

在项目根目录使用 cv_env，按次序执行。依赖现有正常图、分类器、正常特征统计量和项目历史测试清单。锁定文件存在时脚本会阻止覆盖。若已有产物，直接运行检测器自检、报告和解释即可。完整重跑需在新的工作副本中保留协议路径和上游依赖，另用空的本实验输出目录。

```powershell
python -X utf8 research/r098_conservative_path/fit98.py
python -X utf8 research/r098_conservative_path/run98.py calibrate
python -X utf8 research/r098_conservative_path/run98.py evaluate
python -X utf8 research/r098_conservative_path/run98.py report
python -X utf8 research/r098_conservative_path/mechanism98.py
python -X utf8 research/r098_conservative_path/ablate98.py calibrate
python -X utf8 research/r098_conservative_path/ablate98.py evaluate
python -X utf8 research/r098_conservative_path/ablate98.py report
python -X utf8 research/r098_conservative_path/direction98.py
python -X utf8 research/r098_conservative_path/figure98.py
python -X utf8 research/r098_conservative_path/single98.py
python -X utf8 research/r098_conservative_path/direct98.py
```

[单图实现](single98.py)接受 CUDA 上的 float32 张量，形状为批量 × 1 × 128 × 128。直接旋转版 [direct98.py](direct98.py) 的调用相同。直接版用原始四个系数，角度 75.417592°，按正常开发图的平均变化强度与神经版匹配。推理不再执行可逆网络。结果的两列分别是固定中心和按各自预测类校正的读数，分开评价，不合并报警。阈值相等来自校准图在变换中全部保持原判。离散类别选择使校正读数在改判处不连续。自检只验证同一模型的浮点误差和局部梯度存在，不涉及自适应评估。

```python
import sys
import torch
sys.path.insert(0, "research/r098_conservative_path")
from single98 import Endpoints
from direct98 import DirectEndpoints

detector = Endpoints()
with torch.inference_mode():
    result = detector(x)
    score = result["scores"][:, 1]
    alarm = result["alarms"][:, 1]
```

分析阶段用 15° 普通图统一到最多 40 张误报，记录检出率。代码现场报警始终按 17° 正常图锁定的阈值。原实验固定校准和场景划分见 [实验记录](实验记录.md)，上游见 [r093](../r093_activation_integration/integrate93.py) 和 [r091](../r091_feature_dynamics/inputs91.py)。
