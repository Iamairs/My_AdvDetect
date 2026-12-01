# R009 鲁棒特征空间的类条件支持

下一轮候选：观察主预测类别c是否符合独立鲁棒表示z的正常分布。拟合正常训练图各类别均值和共享收缩协方差，用MD、减去全局背景的RMD、类别间距离差以及RMD与锚间隔的max融合做对照。

MD/RMD是已知工具，不宣称原创；推理时类别来自主模型，真实标签只用于正常训练类均值。特征提取使用锚最终线性层前钩子，保留完整梯度，完成后立即移除钩子。

- 普通开发检查：`python scripts/studies/robust_support/run_robust_support.py`
- 参数：`configs/experiments/studies/robust_support/cifar10_pilot.yaml`
- 研究设计：`docs/methods/robust_support/研究设计.md`

真实普通开发及方向差分已完成，RMD优于MD但未超过锚间隔；完整联合PGD正在运行。详见`docs/methods/robust_support/实验记录.md`。后续为`apgd_robust_support.py`补充攻击、`audit_robust_support.py`独立审计及空闲GPU下`benchmark_methods.py`成本测量。普通阶段完成不代表自适应验证完成。
