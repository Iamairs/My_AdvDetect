"""表格中的名称、方法分组、实现口径与诊断说明。"""

from settings import OPT

MODEL_NAMES = {
    "macro": "四模型平均",
    "resnet18": "ResNet18",
    "mobilenet_v1": "MobileNetV1",
    "vgg19": "VGG19",
    "vit_tiny_patch16": "ViT-Tiny/16",
}
ATTACK_NAMES = dict(
    zip(
        OPT["conditions"],
        [
            "FGSM 4/255",
            "PGD 4/255",
            "AutoAttack 4/255",
            "FGSM 8/255",
            "PGD 8/255",
            "AutoAttack 8/255",
            "CW",
            "DeepFool",
        ],
        strict=True,
    )
)
DEC15 = "Aspect-Subspace_1215"
FIVE = "self_consensus"
ASPECT = "original"
BASES = [ASPECT, FIVE, "raw"]
GROUPS = {
    "anchors": "方位子空间与五视图",
    "relation": "跨层邻域关系",
    "curve": "连续方位曲线",
    "position": "位置二阶差分",
    "previous": "参考表中的其他方法",
    "classics": "其他检测器",
    "nulls": "随机对照",
}
ITEMS = {}


def add(group, key, label, views, note, *, important=False, extra=False):
    ITEMS[key] = dict(
        method=key,
        display=label,
        family=group,
        category=GROUPS[group],
        views=views,
        note=note,
        important=important,
        primary=key in OPT["primary"],
        exploratory=extra,
    )


add(
    "anchors",
    DEC15,
    "方位子空间 · 12 月 15 日",
    1,
    "按第一预测类选参考，在拼接特征上保留三个局部方向和 2σ 平行容忍。采用统一场景折复核的八项值。",
    important=True,
)
add(
    "anchors",
    ASPECT,
    "方位子空间 · 第三轮",
    1,
    "给定观测方位，按前两名预测类分别选 32 张近方位参考。各层做软投影折扣，再取两类中较低的分数。",
    important=True,
)
add("anchors", "estimated", "方位子空间 · 估计角度", 1, "先估计目标方位，再执行第三轮方位检测。")
add(
    "anchors",
    FIVE,
    "五视图 · 固定尺度",
    5,
    "白化深层、去均值输出分别减去四邻均值。按正常拟合折的 95% 分位数缩放，取较大值。四个邻位和它们的平均输出都不支持中心预测时优先报警。",
    important=True,
)
add(
    "anchors",
    "raw",
    "五视图 · 原始通道",
    5,
    "只取消深层投影与白化，保留输出分支、最大值融合和类别冲突投票。",
    important=True,
)
add(
    "anchors",
    "view_late",
    "白化深层 · 单独使用",
    5,
    "参考表的单深层差异，经过原 PCA 投影和白化，不含输出分支与投票。",
    important=True,
)
add(
    "anchors",
    "maximum",
    "十三视图 · 原融合取峰值",
    13,
    "每个中心取白化深层与输出的较大响应，再取五个中心的峰值，保留原中心投票。",
    important=True,
)

for key, label, note in [
    (
        "rel_pearson",
        "浅深距离相关",
        "用给定方位在跨类库选最近的 32 张图。每层计算到相同参考的欧氏距离，逐图中心化并除以标准差，异常分为 1 减浅深 Pearson 相关。默认使用原白化特征。",
    ),
    (
        "rel_rank",
        "浅深排名相关",
        "相同参考按浅、深层距离分别排序，并列取平均秩。异常分为 1 减 Spearman 相关。",
    ),
    (
        "rel_ridge",
        "浅层预测深层距离",
        "用正常拟合折的标准化浅层距离预测深层距离向量，按预测均方误差报警。岭惩罚为 1。参考列按参考预测类、角差和行号排序。",
    ),
    ("rel_joint", "浅层和中层预测深层", "将浅层和中层标准化距离并列输入同一岭回归。"),
    ("rel_early_mid", "浅中距离相关", "对相同的 32 张参考，改用浅层与中层的距离相关。"),
    ("rel_mid_late", "中深距离相关", "对相同的 32 张参考，改用中层与深层的距离相关。"),
    ("rel_raw", "原始通道距离相关", "取消投影和白化，直接用浅层、深层的原始通道特征计算距离相关。"),
    (
        "rel_balanced",
        "每类 3 张 · 距离相关",
        "每个预测类别找 3 张近方位参考，共 30 张。各类占据固定列。",
    ),
    (
        "rel_balanced_ridge",
        "每类 3 张 · 岭回归",
        "各类固定 3 个列位置，浅层标准化距离预测深层，检查列对应不足的影响。",
    ),
    ("rel_own", "仅第一预测类 · 距离相关", "限制参考库为当前第一预测类，在其中取最近的 32 张。"),
]:
    add("relation", key, label, 1, note, important=key in OPT["primary"])

for key, label, note in [
    (
        "curve_gap",
        "三层共用方位的额外误差",
        "按预测类别拟合六阶周期傅里叶曲线。三层各自寻找最佳角度，再强制共用一个角度，比较组内方差归一化误差增加了多少。步长 1°，无需查询方位。",
    ),
    (
        "curve_tangent",
        "扣除方位切向后的残差",
        "在给定观测方位计算曲线的导数，扣除误差在该方向的投影，三层平均。",
    ),
    ("curve_known", "给定方位的拟合误差", "直接计算观测方位处的拟合残差，不扣切向分量。"),
    ("curve_best", "最佳共同方位的拟合误差", "三层使用同一方位，在 360 个角度中取最小平均误差。"),
    ("curve_free", "各层自由选角的拟合误差", "三层各自选拟合误差最小的方位，再平均残差。"),
    ("curve_cos", "反推方位角分歧", "对三层最佳角度两两比较，取 1 减角差余弦的均值。"),
    ("curve_axis", "允许前后对称的角分歧", "角差加倍后计算余弦，使相差 180° 的角度等价。"),
    (
        "curve_axis_gap",
        "允许前后对称的额外误差",
        "各层可在相反两个角度间选择，再要求三层共用同一轴线。",
    ),
    ("curve_top2", "前两类择一", "前两名预测类各自计算共用方位的额外误差，取较小值。"),
    (
        "curve_pooled",
        "每层可独立选类",
        "每层每个角度都取各类最小残差，再检查三层共用方位多付出的误差。",
    ),
]:
    add(
        "curve", key, label, 1, note, important=key in ["curve_gap", "curve_tangent", "curve_known"]
    )

for suffix, label in [
    ("early", "浅层"),
    ("middle", "中层"),
    ("late", "深层"),
    ("logits", "分类输出"),
]:
    note = "逐图减去所有类别的平均得分后，" if suffix == "logits" else "取原始通道，"
    add(
        "position",
        "curvature_" + suffix,
        label + " · 中心二阶差分",
        5,
        note
        + "计算中心与上下左右各移一像素后的四邻均值之差，取各维平方均值。无白化、投票或分数融合。",
        important=suffix in ["late", "logits"],
    )
for suffix, label in [("", "深层"), ("_out", "输出")]:
    for kind, variant, detail in [
        ("peak", "峰值", "取五个中心的最大响应。"),
        ("mean", "均值", "对五个中心等权平均。"),
        ("focus", "集中度", "以五个中心的最大响应除以五者之和。和过小时分母下限为 10⁻¹²。"),
    ]:
        add(
            "position",
            "curvature_" + kind + suffix,
            label + " · 五中心" + variant,
            13,
            "原点和四个邻位各计算一次二阶差分，共用 13 个位置。" + detail,
            important=suffix == "" and kind in ["peak", "focus"],
        )
add(
    "position",
    "first_late",
    "深层 · 一阶差分",
    5,
    "分别比较中心与四个邻位的原始深层通道，取四个均方差的平均。",
    important=True,
)
add(
    "position",
    "relative_late",
    "深层 · 二阶与一阶之比",
    5,
    "深层二阶差分均方除以相同五个位置的一阶差分均方。四邻相对中心一起朝相同方向变化时，此比值较大。整组变化乘以同一非零常数时，比值不变（分母超过数值下限）。",
    important=True,
)

for key, label, cost, note in [
    ("deep_and_output", "四向均值 · 无投票", 5, "白化深层与输出取较大值，取消投票。"),
    ("horizontal", "水平双向 · 无投票", 3, "只使用左右两个邻位。"),
    ("unilateral", "单向 · 无投票", 2, "只使用一个邻位。"),
    ("knn", "五视图 · 32 近邻", 5, "正常拟合折用 32 近邻预测响应大小。"),
    (
        "ridge",
        "五视图 · 岭回归",
        5,
        "根据浅中层平移响应估计通常的深层与输出响应。与跨层邻域回归不同。",
    ),
    ("forest", "五视图 · 随机森林", 5, "正常拟合折用随机森林预测响应大小。"),
]:
    add("previous", key, label, cost, note)
for key in ["CSRD", "MSP", "MD", "LR", "LID", "DoFA", "ED", "FS"]:
    add(
        "classics",
        key,
        key,
        None,
        "直接读取指定五视图对比表的同条件结果。该表未提供这项方法的新车分数。",
        important=key == "CSRD",
    )

NULLS = {
    "rel_unpaired": (
        "rel_pearson",
        "距离相关 · 打乱深层次序",
        "将深层距离列统一置换，保留每行的分布，破坏与浅层参考的一一对应。",
    ),
    "rank_unpaired": ("rel_rank", "排名相关 · 打乱深层次序", "对深层距离的秩做同一列置换。"),
    "rel_aznull": (
        "rel_pearson",
        "距离相关 · 打乱方位",
        "在参考预测类内打乱方位，仍按角差选取 32 张。",
    ),
    "rank_aznull": ("rel_rank", "排名相关 · 打乱方位", "在参考预测类内打乱方位，再比较距离排名。"),
    "rel_fixed": ("rel_pearson", "距离相关 · 固定随机库", "对所有查询使用固定的 32 张随机参考。"),
    "curve_gap_null": (
        "curve_gap",
        "共用方位 · 打乱方位",
        "按参考预测类分别打乱方位，重新拟合周期曲线。",
    ),
    "curve_tangent_null": (
        "curve_tangent",
        "切向残差 · 打乱方位",
        "按参考预测类分别打乱方位，再计算切向残差。",
    ),
    "ridge_aznull": (
        "rel_ridge",
        "预测深层 · 打乱方位",
        "在参考预测类内打乱方位，重做检索并重新拟合岭回归。前两模型出结果后追加。",
    ),
}
for base, (_, label, note) in NULLS.items():
    for seed in OPT["relations"]["permute_seeds"]:
        add("nulls", f"{base}_{seed}", f"{label} · {seed}", 1, note, extra=base == "ridge_aznull")
