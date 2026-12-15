# 方位子空间自适应攻击初版

入口为 `run.py`，配置为 `configs/experiments/studies/aspect_adaptive.yaml`。在项目根目录使用具备 CUDA 的 `cv_env` Python 运行。

## 当前验证状态

三项 CPU 单元测试通过，覆盖分数与输入梯度、真实预测分支判定和已有绕过样本的保留。真实分类器的端到端试跑尚未完成核验，当前没有正式自适应结果。

先前试跑在分数一致性断言处失败。当前将固定攻击缓存的核验改为完整测试集、与原归档相同的 32 张批大小，保留原有误差容限。不同 CUDA 批大小导致数值差异是待验证原因，新版仍需要通过试跑。

## 命令

```powershell
Set-Location 'E:\code\AdversarialDefence\My_AdvDetect'
$env:PYTHONPATH = 'src;.'
$env:PYTHONUTF8 = '1'
$pythonExe = 'E:\Environment\Anaconda\envs\cv_env\python.exe'

& $pythonExe -u research/r037_aspect_adaptive/run.py --config configs/experiments/studies/aspect_adaptive.yaml --pilot
if ($LASTEXITCODE -ne 0) { throw '试跑未通过，请保留报错和日志。' }

& $pythonExe -u research/r037_aspect_adaptive/run.py --config configs/experiments/studies/aspect_adaptive.yaml
```

`--pilot` 在开发图上做小批量检查，完整运行包括四个骨干和 4/255、8/255 两档。每类从 15° 正常图留出 50 张用于阈值校准，其余 1,925 张用于评价。先评价 400 张，再扩展到全部 1,925 张，最后对固定顺序最多 48 个未绕过样本进行强化搜索。

完整运行保留原有 PGD、AutoAttack 候选，并联合优化分类错分与检测分数，成功判定使用实际预测类别。方位角、分类器、PCA 和正常训练参考库固定。原 17° 阈值另作转移统计。

中断后重复相同命令可校验并复用已完成批次。配置或代码变化会触发身份检查，修改实验设置时应配置新的输出和缓存根目录。

结果和日志目录为 `outputs/20261215_aspect_adaptive/`，攻击缓存为 `F:/Dataset/AdversarialAttack/attacks/20261215_aspect_adaptive/`。完整指标写入 `metrics.csv`，文字结果为 `实验记录.md`，状态为 `progress.json`。
