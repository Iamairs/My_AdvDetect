# R011：单网络检测的候选条件诊断

这是尚未定型的假设检查，不是新检测器或论文复现。

`probe_local_stability.py`在冻结的现有分类器上，对开发样本执行库函数PGD，寻找4/255内预测变化。目标是原始预测，包括原始分类错误的样本；检验的是局部预测一致性，而非仅计算真实标签攻击成功率。

运行：

```powershell
E:/Environment/Anaconda/envs/cv_env/python.exe research/r011_single_model_directions/probe_local_stability.py
```

参数来自`configs/experiments/studies/single_model_directions/cifar10_local_stability_probe.yaml`；相对路径按项目根目录解析。只读取原权重；候选、身份、配置和摘要保存到被忽略的`outputs/single_model_directions/`。

找到变化是局部一致性不成立的证据；未找到不是认证。只合并各重启的最终候选，不声称检查了全部轨迹。训练身份未知、开发集规模小，不用于最终泛化结论。

最终候选向原图收缩至原差的0.9999，再重新预测；使用float64核算预算，避免float32投影的微小越界。新CPU进程重放：

```powershell
E:/Environment/Anaconda/envs/cv_env/python.exe research/r011_single_model_directions/audit_local_stability.py outputs/single_model_directions/<运行目录>
```

诊断结果与限制记录在`docs/studies/single_model_directions/实验记录.md`；这些结果不能当作某个尚未训练的拒绝头的成败证据。
