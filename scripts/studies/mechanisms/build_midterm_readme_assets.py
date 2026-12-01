"""Build concise figures for the shared-reference midterm README."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import torch
from torchvision.datasets import CIFAR100
from torchvision.transforms import Compose, Resize, ToTensor

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
OUT = ROOT / "docs/studies/mechanisms/assets/midterm_20261104"
C10_P1 = ROOT / "outputs/mechanisms/20261029_120109_mechanisms-p1_36b164"
C10_AA = ROOT / "outputs/mechanisms/20261104_020350_mechanisms-cifar100-shared-autoattack_9def47"
C100_P1 = ROOT / "outputs/mechanisms/20261104_011436_mechanisms-run_720ef7"
C100_AA = ROOT / "outputs/mechanisms/20261104_014115_mechanisms-cifar100-shared-autoattack_e23489"

FONT_FILE = Path("C:/Windows/Fonts/msyh.ttc")
if FONT_FILE.is_file():
    font = fm.FontProperties(fname=str(FONT_FILE))
    plt.rcParams["font.family"] = font.get_name()
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def json_data(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flow_figure():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12, 4.1))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")
    boxes = [
        (0.3, 2.1, 2.0, 1.3, "输入图像 x", "冻结分类器\n预测类别 c", "#dcefeb", "#147d78"),
        (2.8, 2.1, 2.3, 1.3, "跨层特征", "layer2 / 3 / 4\nGAP → PCA32 → 标准化", "#e5edf8", "#486c9b"),
        (5.6, 2.1, 2.5, 1.3, "类别参考库", "每类 K=64 个\n真实参考样本", "#fbf0d5", "#c58a1d"),
        (8.7, 2.1, 2.8, 1.3, "共同参照约束", "所有层共用 w∈ΔK\n解凸 QP 得异常分数 S(x)", "#f4e2e4", "#b45b65"),
    ]
    for x, y, w, h, title, body, fill, edge in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                               facecolor=fill, edgecolor=edge, linewidth=1.5)
        ax.add_patch(patch)
        ax.text(x+w/2, y+h*0.68, title, ha="center", va="center", fontweight="bold", fontsize=11)
        ax.text(x+w/2, y+h*0.31, body, ha="center", va="center", fontsize=9)
    for left, right in [(2.3, 2.8), (5.1, 5.6), (8.1, 8.7)]:
        ax.add_patch(FancyArrowPatch((left+0.04, 2.75), (right-0.04, 2.75), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.4, color="#52616b"))
    ax.text(10.1, 1.43, "分数越大 → 越异常", ha="center", va="center", fontsize=10,
            color="#8d3e49", fontweight="bold")
    ax.text(6.0, 0.55,
            r"$S(x)=\min_{w\in\Delta_K}\sum_{\ell}\rho_\ell\,\|z_\ell(x)-D_{\ell,c}^{\top}w\|_2^2/d_\ell+\eta\|w\|_2^2$",
            ha="center", va="center", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "方法流程.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def metrics_figure():
    rows = [
        ("CIFAR-10\nResNet18", "PGD", .979106, .111),
        ("CIFAR-10\nResNet18", "AutoAttack", .961980, .204),
        ("CIFAR-100\nResNet50", "PGD", .999484, .001189),
        ("CIFAR-100\nResNet50", "AutoAttack", .9981351118, .0083234245),
    ]
    labels = [f"{a}\n{b}" for a, b, _, _ in rows]
    auroc = np.array([r[2] for r in rows])
    bypass = 100*np.array([r[3] for r in rows])
    colors = ["#188b84", "#d17b2d", "#188b84", "#d17b2d"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(rows))
    bars = axes[0].bar(x, auroc, color=colors, width=.68)
    axes[0].set_ylim(.9, 1.005); axes[0].set_ylabel("Paper-protocol AUROC")
    axes[0].set_xticks(x, labels); axes[0].set_title("标准攻击区分能力")
    axes[0].grid(axis="y", alpha=.2)
    for bar, val in zip(bars, auroc):
        axes[0].text(bar.get_x()+bar.get_width()/2, val+.002, f"{val:.4f}", ha="center", fontsize=9)
    bars = axes[1].bar(x, bypass, color=colors, width=.68)
    axes[1].set_ylabel("攻击绕过率 / JASR0 (%)")
    axes[1].set_xticks(x, labels); axes[1].set_title("固定阈值下的成功攻击绕过")
    axes[1].grid(axis="y", alpha=.2)
    for bar, val in zip(bars, bypass):
        axes[1].text(bar.get_x()+bar.get_width()/2, val+.7, f"{val:.2f}%", ha="center", fontsize=9)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#188b84", label="PGD"),
                        plt.Rectangle((0, 0), 1, 1, color="#d17b2d", label="AutoAttack")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.03))
    fig.text(.5, -.03, "开发集探索结果；两域模型与校准集规模不同，不能作单因素因果解释。",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, .03, 1, .94))
    fig.savefig(OUT / "标准攻击对照.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def score_distribution_figure():
    entries = [("CIFAR-10 / ResNet18", C10_AA), ("CIFAR-100 / ResNet50", C100_AA)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=False)
    for ax, (title, directory) in zip(axes, entries):
        result = json_data(directory / "autoattack_metrics.json")
        payload = torch.load(directory / "evaluation.pt", map_location="cpu", weights_only=True)
        y = payload["labels"]
        correct = payload["clean_logits"].argmax(1).eq(y)
        success = correct & payload["adversarial_logits"].argmax(1).ne(y)
        clean = payload["clean_scores"][correct].numpy()
        adv = payload["adversarial_scores"][success].numpy()
        tau = float(result["calibration"]["threshold"])
        ax.hist(clean, bins=32, density=True, alpha=.67, color="#17867f", label="Clean-correct")
        ax.hist(adv, bins=32, density=True, alpha=.55, color="#cc6f3d", label="AutoAttack 成功样本")
        ax.axvline(tau, color="#25364a", linestyle="--", linewidth=1.8, label=f"阈值 {tau:.3f}")
        ax.set_title(title); ax.set_xlabel("方案一异常分数 S(x)"); ax.set_ylabel("密度")
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("同一分数阈值下的 clean / AutoAttack 分数分布（2,000 步 QP）", y=1.04, fontsize=13)
    fig.text(.5, -.04, "分数越大越异常；AUROC衡量排序，阈值下绕过率衡量实际接受的成功攻击。",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "AutoAttack分数分布.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def adaptive_witness_figure():
    source = CIFAR100(str(ROOT / "data"), train=True, download=False,
                      transform=Compose([Resize((224, 224)), ToTensor()]))
    run = C100_P1
    payload = torch.load(run / "adaptive_probe_witnesses.pt", map_location="cpu", weights_only=True)
    audit = json_data(run / "witness_verification.json")["results"]["shared"]
    ids = payload["ids"].tolist()
    labels = payload["labels"].tolist()
    preds = audit["predictions"]
    scores = audit["scores"]
    threshold = audit["threshold"]
    baseline = np.load(run / "scores.npz")
    baseline_ids = baseline["shared_ids"].tolist()
    clean_pred = dict(zip(baseline_ids, baseline["clean_predictions"].tolist()))
    chosen = [i for i, sample_id in enumerate(ids) if clean_pred[sample_id] == labels[i] and preds[i] != labels[i]][:3]
    images = payload["witnesses"]["shared"]["shared"]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9.5, 3.0*len(chosen)))
    if len(chosen) == 1:
        axes = np.asarray([axes])
    for row, index in enumerate(chosen):
        sample_id = ids[index]
        original, label = source[sample_id]
        adv = images[index].clamp(0, 1)
        delta = (adv-original).abs().permute(1, 2, 0).numpy()
        axes[row, 0].imshow(original.permute(1, 2, 0).numpy())
        axes[row, 0].set_title(f"干净图 · 真类 {label} · ID {sample_id}")
        axes[row, 1].imshow(adv.permute(1, 2, 0).numpy())
        axes[row, 1].set_title(f"联合绕过 · 预测 {preds[index]} · S={scores[index]:.3f}≤τ")
        axes[row, 2].imshow(np.clip(delta*8, 0, 1), cmap="magma", vmin=0, vmax=1)
        axes[row, 2].set_title("|δ| × 8（显示增强）")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("CIFAR-100 / ResNet50：白盒联合攻击见证", y=1.01, fontsize=13)
    fig.text(.5, .005, "展示 clean-correct 样本；原始 Linf 预算为 8/255。放大的扰动图仅用于可视化。",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, .03, 1, .96))
    fig.savefig(OUT / "自适应攻击见证.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def hypothesis_chain_figure():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.3); ax.axis("off")
    blocks = [
        (0.25, 3.15, 2.55, 1.25, "观察", "不同层都来自\n同一次正常前向", "#dcefeb", "#147d78"),
        (3.15, 3.15, 2.55, 1.25, "假设 H", "正常图可由同一组\n参考身份共同解释", "#e5edf8", "#486c9b"),
        (6.05, 3.15, 2.55, 1.25, "攻击推论", "攻击可能逐层伪装，\n但共同权重不一致", "#fbf0d5", "#c58a1d"),
        (8.95, 3.15, 2.8, 1.25, "可证伪预测", "PGD/AA 的 G、S\n应高于正常图", "#f4e2e4", "#b45b65"),
    ]
    for x, y, w, h, title, body, fill, edge in blocks:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    facecolor=fill, edgecolor=edge, linewidth=1.5))
        ax.text(x+w/2, y+h*.70, title, ha="center", va="center", fontweight="bold", fontsize=11)
        ax.text(x+w/2, y+h*.30, body, ha="center", va="center", fontsize=9)
    for left, right in [(2.8, 3.15), (5.7, 6.05), (8.6, 8.95)]:
        ax.add_patch(FancyArrowPatch((left+.02, 3.78), (right-.02, 3.78), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.4, color="#52616b"))
    ax.text(6, 2.37, "反证条件：攻击图仍能被同一错误类别参考组合低分解释，或 G 与正常图无差异。",
            ha="center", va="center", fontsize=10, color="#8d3e49", fontweight="bold")
    ax.text(6, 1.25,
            r"$E_{shared}=\min_{w\in\Delta_K}\sum_\ell\rho_\ell e_\ell(w)$,  "
            r"$E_{ind}=\sum_\ell\rho_\ell\min_{w_\ell\in\Delta_K}e_\ell(w)$",
            ha="center", va="center", fontsize=13)
    ax.text(6, .55, r"$G=E_{shared}-E_{ind}\geq 0$  （由“共同 w”是更强约束得到；不是检测保证）",
            ha="center", va="center", fontsize=12, color="#25364a", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "假设推理链.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def shared_increment_figure():
    entries = [("CIFAR-10 / ResNet18", C10_P1), ("CIFAR-100 / ResNet50", C100_P1)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, (title, directory) in zip(axes, entries):
        arrays = np.load(directory / "scores.npz")
        clean_g = arrays["shared_clean_shared"] - arrays["shared_clean_independent"]
        adv_g = arrays["shared_adv_shared"] - arrays["shared_adv_independent"]
        ax.hist(clean_g, bins=28, alpha=.7, color="#17867f", density=True, label="Clean")
        ax.hist(adv_g, bins=28, alpha=.58, color="#cc6f3d", density=True, label="PGD 成功样本")
        ax.axvline(float(np.mean(clean_g)), color="#17867f", linestyle="--", linewidth=1.4)
        ax.axvline(float(np.mean(adv_g)), color="#cc6f3d", linestyle="--", linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel(r"共同约束增量 $G=E_{shared}-E_{ind}$")
        ax.set_ylabel("密度")
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=8)
        ax.text(.97, .95, f"均值 clean={np.mean(clean_g):.3f}\n均值 PGD={np.mean(adv_g):.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#c8d0d8", alpha=.85, pad=3))
    fig.suptitle("假设 H2 的实证检查：攻击样本是否产生更大的共同参照代价？", y=1.03, fontsize=13)
    fig.text(.5, -.03, "G≥0 是约束关系；攻击分布相对 clean 的右移才是需要实验支持的部分。",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "共同约束增量G.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def score_scatter_figure():
    entries = [("CIFAR-10 / ResNet18", C10_P1), ("CIFAR-100 / ResNet50", C100_P1)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=False, sharey=False)
    for ax, (title, directory) in zip(axes, entries):
        arrays = np.load(directory / "scores.npz")
        clean_x, clean_y = arrays["shared_clean_independent"], arrays["shared_clean_shared"]
        adv_x, adv_y = arrays["shared_adv_independent"], arrays["shared_adv_shared"]
        ax.scatter(clean_x, clean_y, s=15, alpha=.32, color="#17867f", label="Clean")
        ax.scatter(adv_x, adv_y, s=15, alpha=.32, color="#cc6f3d", label="PGD 成功样本")
        lim = max(float(np.max(clean_x)), float(np.max(clean_y)), float(np.max(adv_x)), float(np.max(adv_y)))
        ax.plot([0, lim], [0, lim], color="#52616b", linewidth=1, linestyle="--", label="y=x")
        ax.set_title(title); ax.set_xlabel(r"独立分数 $E_{ind}$"); ax.set_ylabel(r"共同分数 $E_{shared}$")
        ax.grid(alpha=.18); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("共同参照与独立参照的逐样本分数关系", y=1.03, fontsize=13)
    fig.text(.5, -.03, "点在对角线上方表示共同权重带来额外拟合代价；颜色区分正常与攻击样本。",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "共同与独立分数散点.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def convergence_figure():
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for title, directory, color in [("CIFAR-10 / ResNet18", C10_P1, "#17867f"),
                                    ("CIFAR-100 / ResNet50", C100_P1, "#cc6f3d")]:
        diag = json_data(directory / "p0_shared_convergence_1000.json")
        steps = sorted(int(k) for k in diag if k.isdigit())
        gaps = [diag[str(k)]["relative_fw_gap_max"] for k in steps]
        ax.plot(steps, gaps, marker="o", linewidth=2, color=color, label=title)
    ax.axhline(1e-5, color="#25364a", linestyle="--", linewidth=1.6, label="验收门限 1e-5")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("FISTA 投影迭代次数"); ax.set_ylabel("最大相对 Frank-Wolfe gap")
    ax.set_title("共同参照 QP 的数值收敛检查")
    ax.grid(which="both", alpha=.18); ax.legend(frameon=False, fontsize=8)
    fig.text(.5, -.03, "这是优化精度检查，不是检测性能或鲁棒性的证明。", ha="center", fontsize=9, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "QP收敛曲线.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    flow_figure()
    metrics_figure()
    score_distribution_figure()
    adaptive_witness_figure()
    hypothesis_chain_figure()
    shared_increment_figure()
    score_scatter_figure()
    convergence_figure()
    print("Wrote figures to", OUT)


if __name__ == "__main__":
    main()
