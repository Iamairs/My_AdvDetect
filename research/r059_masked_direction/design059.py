"""Draw the proposed architecture from a schematic grid. No data or networks are read."""
import os
from functools import lru_cache
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))["output"]
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
SCALE = 2
INK, SUB, LINE = "#112E43", "#4B6071", "#DCE6EC"
GREEN, GREEN_BG, GOLD, BLUE = "#007465", "#EBF7F3", "#AE4E20", "#265E95"
SHAPE_A = {(0, 2), (1, 5), (2, 1), (3, 4), (4, 7), (5, 2), (6, 5), (7, 0)}
SHAPE_B = {(0, 6), (1, 0), (2, 3), (3, 6), (4, 1), (5, 4), (6, 7), (7, 2)}


@lru_cache(maxsize=24)
def font(px, bold):
    return ImageFont.truetype(str(FONTS / ("msyhbd.ttc" if bold else "msyh.ttc")), px * SCALE)


def main():
    img = Image.new("RGB", (1560 * SCALE, 898 * SCALE), "white")
    draw = ImageDraw.Draw(img)
    assert len(SHAPE_A | SHAPE_B) == 16
    assert all((i + 1, j) not in SHAPE_A | SHAPE_B and (i, j + 1) not in SHAPE_A | SHAPE_B
               for i, j in SHAPE_A | SHAPE_B)

    def box(x1, y1, x2, y2, ink, radius=0):
        draw.rounded_rectangle(tuple(SCALE * p for p in (x1, y1, x2, y2)), radius * SCALE, ink)

    def put(x, y, s, size=23, color=INK, bold=False, width=None):
        f = font(size, bold)
        if width is not None:
            assert draw.textlength(s, font=f) <= SCALE * width, s
        draw.text((SCALE * x, SCALE * y), s, fill=color, font=f, anchor="lm")

    def arrow(x, y, x2, y2, color=SUB):
        assert x == x2 or y == y2
        dx, dy = int(x2 > x), int(y2 > y)
        a, b = x2 - dx * 11, y2 - dy * 11
        draw.line((x * SCALE, y * SCALE, a * SCALE, b * SCALE), fill=color, width=3 * SCALE)
        points = [(x2, y2), (a + dy * 7, b + dx * 7), (a - dy * 7, b - dx * 7)]
        draw.polygon([(u * SCALE, v * SCALE) for u, v in points], fill=color)

    def grid(x, y, hide_a, hide_b):
        for i in range(8):
            for j in range(8):
                c = "#D9E4EB"
                if (i, j) in SHAPE_A and hide_a:
                    c = GOLD
                if (i, j) in SHAPE_B and hide_b:
                    c = BLUE
                u, v = x + j * 16, y + i * 16
                box(u, v, u + 13, v + 13, c, 2)

    put(56, 64, "两组细节会怎样共同改变车型得分？", 41, bold=True)
    put(56, 124, "同一张幅度图，三次额外前向。完整图只用于正常分类。", 24, SUB)
    box(1249, 40, 1504, 94, "#F0F4F7", 10)
    put(1273, 67, "待审核方案  ·  未训练", 22, SUB, True, 215)
    box(56, 161, 1504, 162, LINE)
    put(56, 200, "隐藏的细节", 22, SUB, True)
    box(216, 189, 235, 208, GOLD, 3)
    put(245, 200, "A 组", 21, SUB)
    box(319, 189, 338, 208, BLUE, 3)
    put(348, 200, "B 组", 21, SUB)
    put(479, 200, "同一台冻结的 ResNet18", 22, SUB, True)
    put(825, 200, "唯一训练的部分", 22, GREEN, True)
    put(1220, 200, "预测与实测对照", 22, SUB, True)

    grid(56, 276, True, True)
    put(207, 310, "共同起点 C", 26, INK, True)
    put(207, 360, "两组都隐藏", 22, SUB)
    arrow(388, 338, 458, 338)
    box(475, 238, 748, 440, "#F1F5F8", 14)
    put(497, 280, "第二阶段特征", 25, INK, True)
    put(497, 332, "16 × 16 × 128", 22, SUB)
    put(497, 396, "另存 C 的十类得分", 21, SUB)
    arrow(759, 338, 804, 338, GREEN)
    box(817, 238, 1140, 440, GREEN_BG, 14)
    put(840, 279, "共享预测头", 26, GREEN, True)
    put(840, 329, "区域位置 × 类别权重", 22, INK)
    put(840, 369, "两组共 20 个查询", 22, INK)
    put(840, 408, "交叉注意力读取上下文", 22, INK)
    arrow(1151, 338, 1200, 338, GREEN)
    box(1213, 238, 1504, 440, GREEN_BG, 14)
    put(1236, 279, "正常响应的分布", 25, GREEN, True)
    put(1236, 332, "预期改变量", 22)
    put(1236, 372, "各自波动范围", 22)
    put(1236, 412, "两组的相关性", 22)
    arrow(1358, 450, 1358, 523, GREEN)

    grid(56, 490, False, True)
    grid(56, 656, True, False)
    put(207, 533, "只放回 A", 25, INK, True)
    put(207, 578, "B 仍隐藏", 22, SUB)
    put(207, 699, "只放回 B", 25, INK, True)
    put(207, 744, "A 仍隐藏", 22, SUB)
    for y in (552, 718):
        arrow(388, y, 458, y)
        box(475, y - 53, 748, y + 53, "#F1F5F8", 14)
        put(497, y - 19, "读取十类得分", 24, INK, True)
        put(497, y + 24, "减去 C 的十类得分", 21, SUB)
        arrow(759, y, 804, y)
    box(817, 499, 1140, 771, "#F1F5F8", 14)
    put(840, 549, "实测 A 的影响", 24, GOLD, True)
    put(840, 611, "对同一对车型，分别看", 22)
    put(840, 653, "两次分差改变了多少", 22)
    put(840, 717, "实测 B 的影响", 24, BLUE, True)
    arrow(1151, 635, 1200, 635)
    box(1213, 535, 1504, 771, INK, 14)
    put(1237, 581, "两组是否都", 26, "white", True)
    put(1237, 626, "超出正常预期，", 26, "white", True)
    put(1237, 671, "且偏向同一对", 26, "white", True)
    put(1237, 716, "车型的同一方？", 26, "white", True)
    box(56, 818, 1504, 819, LINE)
    put(56, 857, "色块仅示意隐藏位置。每个 2×2 小块保留均值。放回的都是待测图自身的像素，预测头看不到这些细节。", 21, SUB)
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / "待审核网络结构.png")
    img.thumbnail((1280, 760), Image.Resampling.LANCZOS)
    img.save(OUT / "design_preview.png")


if __name__ == "__main__":
    main()
