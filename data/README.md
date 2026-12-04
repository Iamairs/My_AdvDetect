# 本地数据

数据目录由 `.gitignore` 排除，不提交原始数据或转换副本。

- `mstar_soc_gray/`：从 `F:/Dataset/MSTAR/MSTAR_binary/dataset/soc/raw` 转换的 MSTAR SOC 灰度图。转换清单记录来源、类标签、原 train/test、俯仰角、尺寸和显示映射。
- 训练命令：`python scripts/training/mstar/convert_mstar_raw.py --config configs/models/mstar/mstar_resnet18.yaml`
- 变换为复数幅度 `sqrt(I^2+Q^2)`，转 `20 log10(magnitude)`，按仅由训练子集估计的全局分位数裁剪并映射成 8-bit 灰度；统一缩放到 128×128。
- 原始 train 按类分为模型 train/val；官方 test 原样保留。MSTAR SOC 的 17°/15°俯仰角划分不互换。

输出图像是便于分类器输入的显示灰度表达，不替代经校准的 SAR 后向散射物理量。
