# 渐进压缩与同图特征比较

[实验结果](结果.md) · [拟合、评价和复核记录](实验记录.md) · [主配置](protocol.yaml)

本目录包含 MSTAR 和冻结 ResNet18 上的探索性实验。原始方向使用有序编码器，后续对照中最方便单独使用的是同图类内马氏距离。下面的程序只导出这个对照，保留原分类器和小型条件采样网络。压缩轨迹的训练和各项原始结果请看上面的记录。

## 单张幅度图

默认从该项目下的 [compact](../../outputs/20270101_渐进特征压缩预检/compact/) 读取 detector.pt 和 lock.json。两者只保存在本机。若单独拷走到别处，命令中用 --folder 指定这两个文件所在的目录。程序依赖 PyTorch、NumPy、Pillow、PyYAML。推理不依赖训练缓存。请使用可信的本地模型文件。

```powershell
python -X utf8 research/r087_progressive_compression/detect87.py "F:\路径\单张图.npy" --device cpu
```

也可以在 Python 中直接传入一个形状为 (1,1,128,128) 的 float32 数组。输入是项目的线性幅度，范围 [0,1]。模型内部做归一化。不会自动缩放图像尺寸、取对数或按单图动态范围拉伸。文件支持 8 位单通道 PNG，或单张 uint8、浮点数 NPY。

```python
from research.r087_progressive_compression.detect87 import Detector, chip

detector = Detector(device="cpu")
result = detector.detect(chip("chip.npy"))
print(result)
```

prediction 是原输入的预测车型，score 越大越异常，threshold 从 17° 正常校准图固定，严格超过才触发 alarm。changed_views 记录 8 个重采样版本中有几份发生改判，只用于解释。现场不使用真类、真实方位角、邻近视角图或已知干净图。该脚本用于普通推理，没有验证自适应攻击。

## 核查

在项目目录用 cv_env 的 Python。已有冻结输出时可直接运行下面的检查，不会重新训练。

```powershell
foreach ($step in 'test87','audit87','diagnose87','verify87','figures87') {
    python -X utf8 "research/r087_progressive_compression/$step.py"
    if ($LASTEXITCODE -ne 0) { throw $step }
}
```

从头生成整套工件需要历史数据和上游模型，运行顺序见[实验记录](实验记录.md)。在现有输出目录中重跑基线评价会生成新的时长记录，使下游绑定失效。复核已有结果请使用上面的只读检查和制图步骤。
