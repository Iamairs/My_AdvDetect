# R008 独立鲁棒语义参照

`detector.py`实现锚对主预测类别的支持间隔及与R007的max/mean融合；`guard.py`实现分量阈值各自固定、任一异常拒绝的误报预算规则。`adaptive.py`是R005攻击的独立研究副本，增加锚目标排序和进度输出，不修改R005。

- 外部资产：`python scripts/common/fetch_robust_anchor.py`
- 第一轮：`python scripts/studies/robust_anchor/run_robust_anchor.py`
- 全9目标强化：`python scripts/studies/robust_anchor/probe_budget_guard.py`
- 独立重载：`python scripts/studies/robust_anchor/audit_robust_anchor.py --run-dir <本机运行目录>`
- 参数：`configs/experiments/studies/robust_anchor/`
- 资源归因与真实结果：`docs/methods/robust_anchor/实验记录.md`

采用额外对抗训练及1000万合成图训练的公开锚；其能力不是本项目原创。小规模开发中锚优于LR，融合尚未优于锚，强化攻击与独立留出确认不可省略。
