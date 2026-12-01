# R010 条件创新量

`detector.py`用正常鲁棒表示预测弱模型各类别分数，检查MSE、白化及决策方向标准化残差；`controls.py`提供简单置信度对照。基础版是条件均值+共享协方差；`heteroscedastic.py`另实现输入相关误差尺度、固定相关矩阵，使用正常4折OOF残差训练。

- CPU预筛：`python scripts/studies/conditional_innovation/fit_cached_innovation.py`
- 像素/梯度及廉价联合否证：`python scripts/studies/conditional_innovation/probe_innovation.py --source-run <缓存预筛> --reference-run <R009补充攻击>`
- 参数：`configs/experiments/studies/conditional_innovation/`
- 设计、已有来源及真实记录：`docs/methods/conditional_innovation/`

真实像素开发否证和独立审计已完成：MSE/白化16/16绕过，方向/绝对方向15/16，输入相关尺度4种分数13/16；原参照、预测头和简单组合9/16。未发现复杂残差相对简单组合的收益。

用户已允许工程组合。简单组合补全全9目标PGD/APGD/Square后仍9/16，独立重放通过，目前以冻结方法进入新的1000正常评价、64图标准AA和强联合确认。独立结果尚未完成；不能由普通攻击结果声称自适应鲁棒。真实运行见`docs/project/研究目标与进度.md`。
