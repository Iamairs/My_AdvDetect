# 同图重采样与残差块位移

[实验结果和取舍](结果.md) · [实验记录与复跑](实验记录.md) · [本机推理文件](../../outputs/20270101_同图重采样与特征流预检/compact/)

从 F 盘的项目根目录启动，使用 cv_env。输入是与本次 MSTAR 转换保持一致的 128×128 线性幅度灰度图，或同尺寸单图 NPY。程序接受 uint8 和范围为 [0,1] 的浮点数组，拒绝自动改尺寸、彩色转灰度和逐图归一化。

```powershell
python -X utf8 research/r086_local_flow/detect86.py data/mstar_soc_linear_v1/test/2S1/HB14936.png
python -X utf8 research/r086_local_flow/detect86.py data/mstar_soc_linear_v1/test/2S1/HB14936.png --mode neural
```

默认 matrix 使用高斯条件期望合并后的矩阵。neural 加载时间和车型调制的神经网络。每次调用只输出所选方法的结果，可用 --device cpu。prediction 是分类器对原输入的车型预测，score 是同图距离，threshold 在 17° 正常图上确定。只有 score 严格大于 threshold 时 alarm 才为真。两套读数的尺度不同，不要直接比较分数高低。

上述示例图，两种模式均预测 2S1，矩阵分数约 0.01288，阈值 0.02881，神经分数约 0.01618，阈值 0.02745。两者均未报警。使用固定的 8 份随机数，单张图要对原图和 8 个细节版本做前向计算。CPU 和 GPU 或分批方式改变可能导致微小数值差别。

只部署单图入口时，使用 --folder 指向本地导出目录。两种模式都需要 lock.json 和 measure.pt，前者记录阈值、车型和哈希，后者包含冻结的重采样器、固定随机数和 ResNet18。矩阵版额外需要 matrix.npy，神经版额外需要 neural.pt。文件在本机输出目录，未上传权重。只加载可信的本地工件。入口不读取历史攻击或其它输入。初步测试限于现有数据，报警不能直接作为确认输入受到攻击的依据。

## 怎样核对数字

主输出保留最初约定的同图方差校正分数 local_transport 以及省去方差校正的 local_raw。后续分解保存在 contrasts，下标 raw_gaussian 指五点解析高斯版本，raw_frozen 固定原预测车型，raw_center 只做类中心修正。compact 中的 neural 和 matrix 分别复算 local_raw 和 raw_gaussian，ridge 是同图位移差上的正则化马氏距离。三套表复用相同编号，只合计一次分母。

[直接与迁移细表](../../outputs/20270101_同图重采样与特征流预检/compact/metrics.csv) · [实际固定阈值误报](../../outputs/20270101_同图重采样与特征流预检/compact/normal.csv) · [模型导出核验](../../outputs/20270101_同图重采样与特征流预检/compact/equivalence.csv) · [校准敏感性](../../outputs/20270101_同图重采样与特征流预检/compact/threshold_check.csv)
