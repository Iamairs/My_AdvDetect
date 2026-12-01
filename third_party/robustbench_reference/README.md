# 固定的鲁棒参照架构

`resnet.py`是RobustBench上游文件的未修改副本，提交为`3611879e5c12b4cafdfa40e2df248e2ac9fa9407`。代码SHA为`e29291f5c1c97a823c14c23f67008ed9cedb7eb0a5bad931be9720371bfa2112`，与原cv_env实验实际使用文件逐字节相同。

原始文件、提交和许可地址及哈希记录在`PROVENANCE.json`；完整上游`LICENSE`保留在本目录，代码使用MIT许可。本项目仅使用`ResNet18()`构造CIFAR-10 Linf的Sehwag2021Proxy_R18，其他架构函数作为上游原文件内容保留。

不包含任何模型权重或数据。原公开权重仍位于忽略目录`checkpoints/anchors/`。公共加载器是`src/advdetect/models/robust_reference.py`；独立正常拟合和推理只依赖PyTorch与本文件，不必依赖环境中没有版本记录的RobustBench整包。旧研究/冻结攻击入口保留原加载器。

不要格式化此上游快照；其字节哈希属于模型身份。修改实现需要新资产身份与重新验证。
