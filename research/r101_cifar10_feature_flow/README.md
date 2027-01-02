# 在 CIFAR-10 复查层间流匹配

先看[结果](结果.md)和[运行记录](实验记录.md)。[输出目录](../../outputs/20270102_CIFAR10层间流匹配与改进/)单独保存模型、校准记录、回放分数和统计表。这里的脚本用于复核一批已有数据，依赖本机历史产物。

## 环境和输入

本次从提交 `17e36f9f943d6aac6db4ef2e55f7446f00e2f4fd` 开始，使用项目的 `cv_env` 环境、PyTorch 2.5.1+cu121、RTX 3050 Laptop GPU。跟踪文件按 UTF-8 和 LF 保存，读取 CSV 可用 UTF-8-SIG。图中中文首选微软雅黑。

[protocol.yaml](protocol.yaml) 记录分类器、RGB 采样器、分组、历史实验清单和重抽设置。需要保留 [r088](../r088_cross_classifier/protocol.yaml) 的原始 CIFAR-10 划分和历史缓存、训练好的 RGB 采样器、分类器与正常统计量，以及 [r100](../r100_orbit_transfer/protocol.yaml) 冻结的校准结果、同一数据集的直接和迁移回放包。历史代码的完整性检查还会读取其他数据集的校准清单。MSTAR 对照只读[分析配置](分析.yaml)指定的旧表。没有创建新攻击样本。

训练特征取自最后一个残差块的输入、输出和末次 ReLU 前的值。空间平均后均为 512 维。原版的速度网络以 256 个隐藏单元处理当前特征，时间分支用 32 个隐藏单元输出缩放量和偏置，最后预测 512 维位移。训练参数继承 [r084](../r084_feature_flow/protocol.yaml) 和 [r085](../r085_velocity_distribution/protocol.yaml)。位移条件流用 10 类提示，训练时有一半概率遮掉提示。分析时在 0.1、0.3、0.5、0.7、0.9 五个位置分别对正负噪声预测取平均。预测类别来自输入本身。

同图版本沿用 [r086](../r086_local_flow/protocol.yaml) 的残差和矩阵计算。额外的 8 份图来自 r088。每张图分成 2×2 小块，固定棋盘格一半小块的行列和，重抽对角细节。RGB 通道共用网络和抽样分位数。类别不固定的版本使用各自预测类别。积分版本直接调用 [r091 的 transport](../r091_feature_dynamics/run91.py)，步长固定为 1/16。所有版本独立使用，检测分数越高越异常。

## 复查

从项目根目录用 PowerShell 执行。以下命令在本机已有分数时只读取结果、复核锁定信息并重建统计表和图。

```powershell
$folder = 'research/r101_cifar10_feature_flow'
$python = 'E:/Environment/Anaconda/envs/cv_env/python.exe'
foreach ($stage in 'audit101','intervals101','report101','plot101') {
    & $python -X utf8 -u "$folder/$stage.py"
    if ($LASTEXITCODE -ne 0) { throw $stage }
}
```

要从本机原始正常图开始检查，可以先运行以下四步，再执行上面的统计命令。已有训练清单、校准清单和打分记录会触发读回核验，不会覆盖已完成的实验。

```powershell
$folder = 'research/r101_cifar10_feature_flow'
$python = 'E:/Environment/Anaconda/envs/cv_env/python.exe'
foreach ($stage in 'base101','fit101','score101','replay101') {
    & $python -X utf8 -u "$folder/$stage.py"
    if ($LASTEXITCODE -ne 0) { throw $stage }
}
```

`base101` 提取正常特征，`fit101` 训练四个网络，`score101` 用正常开发图估计误差尺度并由独立正常校准图给出固定阈值。[replay.yaml](replay.yaml) 绑定本次正常校准的 SHA-256。新训练或其他硬件若产生不同摘要，需要作为另一轮实验保存，先核对正常图的版本和划分，再记录那一轮自己的校准摘要。原始网络和统计文件保存在输出目录的 fit 下，模型与权重不进入 Git。

`replay101` 只用原有样本和身份记录。正式分数在 `verified_scores`。第一次检查分批顺序时留下的 `scores/normal.npz` 仅用于数值复核。`audit101` 从秩和独立计算 AUROC，并逐项检查阈值、原图与受扰图身份、三组来源和历史对照判决。`intervals101` 在每个真实类别内按底图有放回重抽，保留同一底图下各攻击的关联。`report101` 将秩和与常规统计逐项比对并生成结果表。`plot101` 从核验后的汇总表绘制同一张 PNG 和 SVG。

## 读表

[检测指标.csv](../../outputs/20270102_CIFAR10层间流匹配与改进/检测指标.csv) 用百分数。其余机器可读表的率为 0 到 1。每一来源都按 FGSM、PGD、AutoAttack 等权平均，张次不可当作独立图像数。改判分组沿用全体正常图的 ROC 阈值。

- `summary.csv` 和 `conditions.csv` 分别保存所有列的宏平均值与逐项结果。auc、tpr5、tpr、fpr 分别为 AUROC、TPR@5%、固定 TPR、固定 FPR。
- `clean.csv` 给出每项正常分数的两条阈值、误报、自然错分和重采样改判。 `descriptive.csv` 保存逐位置误差、各位置贡献比例的中位数和秩相关。
- `paired.csv` 仅用于比较同底图的直接和迁移。 `discordant.csv` 按相同的正常误报数统计两种方法各自检出和漏掉多少。
- `intervals.csv` 的 subtract 为空时表示该方法的估计，否则为 method 减去 subtract。 `mstar.csv` 只对照同为 ResNet18、8/255 的三项。
- `flow` 指五点原版。 `flow_03` 是正向积分的第三步。 `flow_3` 属于上轮三位置局部细节旋转，计算和输入次数都不同。 `middle` 是原版中点，`transport_mid` 是条件流中点。 `ridge_start` 是单步线性回归，`ridge` 指同图位移马氏距离。
