# 冻结方位子空间检测器的CW与DeepFool补充实验

复用 `outputs/20261215_aspect_adaptive/` 中已完成实验的权重、参考库、PCA、方位角、正常阈值和评价划分，不修改r037代码或产物。

四个分类器各补充CW与DeepFool，共8组，每组1,925张图。二者均为标准分类攻击，不是针对检测器的自适应攻击。L2攻击不设置4/255或8/255预算，同时保存实际L2、Linf扰动。

CW沿用项目实现：1000步、c=1、lr=0.01、kappa=0，保留torchattacks提前停止，未做c的二分搜索。DeepFool为50步、overshoot=0.02。攻击成功率、成功攻击检出率、全输出和成功子集AUROC分别报告。攻击失败返回的原图仍计入全输出AUROC，不据此声称检测器能识别所有扰动。

项目根目录运行：

```powershell
$pythonExe = 'E:\Environment\Anaconda\envs\cv_env\python.exe'
& $pythonExe -u research/r038_aspect_cw_deepfool/run.py --pilot
& $pythonExe -u research/r038_aspect_cw_deepfool/run.py
```

重复同一命令即可续跑。每批检查输入绑定与文件哈希。`--models resnet18 vgg19` 可只跑指定模型；之后可不带此参数补齐其余模型。配置或源代码变化会拒绝复用缓存，应使用新输出目录，不要删除绑定来绕过核验。

小规模检查为每类1张，写入独立的 `pilot/` 子目录，不混入正式指标。正式结果保存至 `outputs/20261215_aspect_cw_deepfool/`；攻击图像逐批存入 `F:/Dataset/AdversarialAttack/attacks/20261215_aspect_cw_deepfool/`。所有文本以UTF-8读写。指标写入 `metrics.csv` / `metrics.json`，记录写入 `实验记录.md`，进度写入 `progress.json`。
