# 单图条件重采样与局部自监督预检

[结果和分母](结果.md) · [逐轮动机、文献及失败记录](实验记录.md) · [输出目录](../../outputs/20270102_条件重采样与颜色细节)

沿用 [r088 的权重和数据清单](../r088_cross_classifier/protocol.yaml) 与 [r100 的来源样本](../r100_orbit_transfer/README.md)。各接收模型沿用 r088 的末层卷积特征或 ViT 分类头输入。原图和八个版本的特征均扣除对应预测类别的正常中心，比较原图与八份结果平均值的平方马氏距离。无需真实标签、方位或另一张参考图。

自监督支路使用另一个条件模型。对 2×2 块做 Haar 分解，小网络从块均值、水平和垂直差及其邻域预测对角细节的拉普拉斯位置和尺度。RGB 拆成一个亮度方向和两个色差方向。将实际对角细节减去预测位置再除以预测尺度，加上原图减局部均值的高通信息，送入小卷积网络。32 个输出通道按空间中心化、单位化后计算两两相关，再用两层全连接网络输出一个分数。

训练从正常图裁出 32×32 区域，同一份随机场生成原样、独立噪声和滤波噪声三种输入。原样和独立噪声同属负类，滤波噪声为正类。滤波前后每个通道的噪声均方根相同，叠加后限幅可能打破该等式。未使用任何攻击图训练。三种输入配置分别训练，训练批量均为 96，推理按 depend.yaml 的数据集批量。自监督头输出与原距离的对数各减开发集中位数，再除以第 95 分位数与中位数之差，取较大者。最后使用独立正常校准集，严格大于向上取整的第 0.95×(n+1) 顺位值时报警。

CIFAR 各用 10,000 张拟合、128 张开发条件模型、另 1,024 张开发自监督网络与尺度、1,000 张校准，测试 2,000 张。MSTAR 的前两种网络共用 1,926 张训练、412 张开发，409 张 17° 图校准，15° 第 2 折 818 张正常图评估，另有 1,013 张未见车辆。原 r088 的采样器训练单独沿用其配置。成功张次只含底图判对且受扰后误判的历史记录。正常对照保留自然错分。历史样本已多次使用，未做自适应测试。ResNet18 的区间用 2,000 次配对重采样，CIFAR 按类别分层，MSTAR 按场景抽取，未计训练、校准和反复探索带来的不确定性。

## 复查

在 F 盘项目的 cv_env 环境使用 UTF-8。已有产物只复核可在本目录运行 python report102.py、python figures102.py 和 python cross_report102.py。后者完全基于缓存，不需要继续跑普通退化推理。

从上游已冻结的本地数据开始重算时，依次运行以下脚本。每行中从左到右的拟合、校准及评价均为独立进程。先核对各 YAML 和已绑定的 r088、r100 历史文件。锁中保存代码、数据或上游锁的 SHA-256，改动后不要复用旧文件。

```text
detail102.py   score102.py      evaluate102.py
nuisance102.py                  replay102.py
color102.py                     color_replay102.py
spatial102.py                   spatial_replay102.py
response102.py                  response_replay102.py
depend102.py                    depend_replay102.py
range102.py
gram102.py                      gram_replay102.py
moment102.py                    moment_replay102.py
regress102.py                   regress_replay102.py
report102.py   figures102.py    range_replay102.py
cross102.py    cross_replay102.py direct    cross_report102.py
```

report102.py 汇总 ResNet18 直接与其他来源的迁移结果。summary.csv 为分来源均值，metrics.csv 为逐项，controls.csv 为普通退化误报，intervals.csv 为配对区间，same_ids.csv 为对齐成功底图的诊断。range_replay102.py 另输出 specificity.csv 和 range_controls.csv。cross_report102.py 只读十个分类器的直接攻击结果，direct_summary.csv 的 common 取不同模型各自成功底图的逐项交集。fpr_lower_bound.csv 从同一组图像的自监督分数和每台模型的联合阈值直接判断必然报警的样本，给出误报下界。只有文件名中标明百分数的表格使用 0 到 100，其余指标均为 0 到 1。
