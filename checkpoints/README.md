# 本地模型权重

分类器权重由 `.gitignore` 排除，不提交到版本库。

- MSTAR ResNet18 权重写入 `checkpoints/classifiers/mstar/`。
- 权重内保存模型状态、类别顺序、灰度归一化统计、训练种子、最佳验证轮次和数据配置。
- 训练结果及完整逐轮记录写入 `outputs/mstar_training/`。
