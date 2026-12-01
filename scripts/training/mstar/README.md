# MSTAR v3 分类器训练

使用预先转换的 MSTAR 平方根幅度 v3 数据。将 `train/`、`val/`、`test/`、`conversion_manifest.json` 和 `DATASET_STATUS.json` 放在 `data/mstar_soc_sqrt_v3/`。训练入口会核对数据清单，并将权重与数据版本绑定。

在项目根目录安装项目依赖后运行。下列配置在 CUDA 上使用混合精度。

```powershell
python scripts/training/mstar/train_mstar_resnet18.py --config configs/models/mstar/mstar_aconvnet_gap128_v3_augmented.yaml
python scripts/training/mstar/train_mstar_resnet18.py --config configs/models/mstar/mstar_mobilenet_v1_v3_augmented.yaml
python scripts/training/mstar/train_mstar_resnet18.py --config configs/models/mstar/mstar_vit_tiny_patch16_v3_augmented.yaml
```

各组使用完整的单通道 128×128 切片。AConvNet 在最后一层卷积后对每类响应做全局平均。训练增强包括最大 6 像素的平移和最多 ±12% 的亮度、对比度变化。验证和测试图仅做张量转换及训练集统计量归一化。按验证准确率选权重，同分时选择验证交叉熵较低的一轮。

每次运行的配置、逐轮历史和测试结果写入 `outputs/mstar_training/`。最佳权重写入 `checkpoints/classifiers/mstar/`。`advdetect.models.mstar.MstarClassifier` 可从权重重建模型，接收 `[0, 1]` 的单通道图像并在内部归一化。
