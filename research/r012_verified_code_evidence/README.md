# R012：部分可靠编码证据

未定型的单网络候选；目前只有设计及有限组合空间核对，没有图像算法实现、神经网络界计算或训练结果。

`check_code_geometry.py`检查码字接受区不重叠、部分固定判断阻止错误接受的条件，以及条件失败时在抽象输出空间中的反例。它不假定神经网络能学到这些可靠判断。

```powershell
E:/Environment/Anaconda/envs/cv_env/python.exe research/r012_verified_code_evidence/check_code_geometry.py
```

配置：`configs/experiments/methods/verified_code_evidence/p0_code_geometry.yaml`。输出在忽略目录`outputs/verified_code_evidence/`。设计与限制见`docs/methods/verified_code_evidence/研究设计.md`。
