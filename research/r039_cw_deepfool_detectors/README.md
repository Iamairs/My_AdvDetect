# CW与DeepFool缓存上的多检测器统一评价

输入为r038已完成的四分类器CW与DeepFool攻击缓存。比较CSRD、FS、LID、MD、LR、DoFA、MSP、ED和已完成的方位子空间结果，共72行正式指标。不重新生成攻击，不重新拟合检测器，不根据测试攻击修改参数。

使用同一套500张15°正常校准图与1,925张评价图；每个分类器×检测器分别校准5%目标误报率，同一个阈值用于两种攻击。原始权重、训练参考身份、PCA、线性判别器、LR回归器与DoFA遮挡配置均保持固定。

为与r038一致，正式评分采用32张部署批次。恢复后先用旧16张捕获批次核验已有正常分数；LID必须另外使用完整2,425张正常查询矩阵核验，避免torch.cdist矩阵尺寸变化造成浮点差异。正式分数和阈值都按同一新评分批次重算，旧批次与新批次差异保存在`deployment_batch_drift.json`。

CSRD从保存的PCA与参考索引重建参考矩阵和QP，不重新挑参考。LID仅按旧索引重新提取训练参考特征；LR、MD、DoFA直接恢复已有参数。部分旧的仅正常拟合阶段未将`detectors.pt`写入原校验清单，因此本轮固定其当前SHA-256，并用原清单已校验的正常分数核验恢复结果，不能把当前哈希宣称为历史哈希。

项目根目录运行：

```powershell
$pythonExe = 'E:\Environment\Anaconda\envs\cv_env\python.exe'
& $pythonExe -X utf8 -u research/r039_cw_deepfool_detectors/run.py --pilot
& $pythonExe -X utf8 -u research/r039_cw_deepfool_detectors/run.py
& $pythonExe -X utf8 research/r039_cw_deepfool_detectors/summarize.py
```

相同命令可续跑，已核验的评分批次自动跳过。`--models resnet18 vgg19`仅运行指定分类器，之后不带此参数可补齐其他模型。配置或源代码变更须使用新的输出目录，不删除绑定文件来绕过核验。

结果根目录：`outputs/20261216_aspect_cw_deepfool_detectors/`。指标为`metrics.csv` / `metrics.json`，表格为`实验记录.md`，状态为`progress.json`。各模型目录保存阈值、恢复核验、数值差异和逐批分数；不复制大体积攻击图。

全部完成后执行`summarize.py`，核验72组覆盖、统一分母、500张正常校准、两攻击共用阈值、方位子空间指标与r038一致性及指标范围，生成红蓝标记AUROC前两名的`检测性能汇总.md`和`completion_audit.json`。

AUROC同时记录全攻击输出、仅攻击侧筛成功、双方均筛选三种口径；表格明确列出口径。检出率分母为原图正确且攻击后错分的图。LID、DoFA的训练侧PGD拟合不使用本轮测试攻击；DoFA为项目既有MSTAR适配，不能称为原论文完整预算复现。
