# LR ResNet18 层组合实验

本目录记录独立的 Layer Regression 适配实验。原始 LR 源码和原有配置不修改。

运行入口：

```powershell
python scripts/studies/lr_resnet18/run_lr_sweep.py sweep --config configs/experiments/studies/lr_resnet18/mstar_lr_sweep.yaml
python scripts/studies/lr_resnet18/run_lr_sweep.py sweep --config configs/experiments/studies/lr_resnet18/cifar10_lr_sweep.yaml
python scripts/studies/lr_resnet18/run_lr_sweep.py evaluate --run <sweep_run>
python scripts/studies/lr_resnet18/run_lr_sweep.py adaptive --run <sweep_run>
```

实验结果和协议限制见[实验记录](实验记录.md)。特征缓存默认在 F 盘，运行输出在 `outputs/lr_resnet18/`，二者均不提交。
