"""Plot first-principles geometry and measured adaptive-attack witnesses."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() and (p / "src/advdetect").is_dir())


def error_margin(logits, labels):
    true = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.masked_fill(torch.nn.functional.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1)
    return (other - true).numpy()


def panel(ax, x, y, tau, title, colors):
    xmin = min(float(np.min(x)), 0.0)
    xmax = max(float(np.max(x)), 0.0)
    xpad = max((xmax - xmin) * 0.05, 0.05)
    ymin, ymax = min(float(np.min(y)), tau), max(float(np.max(y)), tau)
    ypad = max((ymax - ymin) * 0.06, 0.02)
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.add_patch(Rectangle((0, ymin - ypad), xmax + xpad, tau - (ymin - ypad),
                           color="#DDEFE4", alpha=0.75, zorder=0))
    ax.axvspan(0, xmax + xpad, color="#F7DDDE", alpha=0.38, zorder=0)
    ax.axvline(0, color="#687078", lw=1.1)
    ax.axhline(tau, color="#A33A45", lw=1.5, ls="--", label=f"threshold = {tau:.3f}")
    ax.scatter(x, y, c=colors, s=31, alpha=0.82, edgecolors="white", linewidths=0.35)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("primary-model error margin  max(j != y) f_j - f_y")
    ax.set_ylabel("detector anomaly score (lower is accepted)")
    ax.grid(True, alpha=0.2)


def main():
    dynamic = ROOT / "outputs/mechanisms/20261104_030847_mechanisms-cifar100-dynamic-adaptive_b9d3c6"
    anchor = ROOT / "outputs/mechanisms/20261104_041408_mechanisms-cifar100-robust-anchor-conflict_f6ff7a"
    dyn_metrics = json.loads((dynamic / "independent_witness_audit.json").read_text(encoding="utf-8"))
    anchor_metrics = json.loads((anchor / "robust_anchor_conflict_metrics.json").read_text(encoding="utf-8"))
    batches = [torch.load(path, map_location="cpu", weights_only=True) for path in sorted(dynamic.glob("batch_*.pt"))]
    shared_logits = torch.cat([b["logits"] for b in batches])
    labels = torch.cat([b["labels"] for b in batches])
    shared_margin = error_margin(shared_logits, labels)
    shared_score = np.asarray(dyn_metrics["adv_scores"])
    shared_tau = float(dyn_metrics["recomputed_threshold"])
    shared_ok = shared_score <= shared_tau

    saved = torch.load(anchor / "adaptive_witnesses.pt", map_location="cpu", weights_only=True)
    anchor_logits = saved["primary_logits"]
    anchor_margin = error_margin(anchor_logits, saved["labels"])
    anchor_score = saved["scores"].numpy()
    anchor_tau = float(anchor_metrics["protocol"]["threshold"]["threshold"])
    anchor_ok = anchor_score <= anchor_tau
    anchor_true_margin = saved["anchor_logits"].gather(1, saved["labels"][:, None]).squeeze(1) - saved[
        "anchor_logits"].masked_fill(torch.nn.functional.one_hot(saved["labels"], 100).bool(), -torch.inf).amax(1)
    anchor_true_margin = anchor_true_margin.numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True)
    panel(axes[0], shared_margin, shared_score, shared_tau, "A. Shared-reference score",
          np.where(shared_ok, "#198754", "#C23B4A"))
    axes[0].text(0.03, 0.96, f"accepted wrong: {int(shared_ok.sum())}/64", transform=axes[0].transAxes,
                 va="top", fontsize=10, color="#176B45")
    panel(axes[1], anchor_margin, anchor_score, anchor_tau, "B. External robust-anchor score",
          np.where(anchor_ok, "#198754", "#C23B4A"))
    axes[1].text(0.03, 0.96, f"accepted wrong: {int(anchor_ok.sum())}/64", transform=axes[1].transAxes,
                 va="top", fontsize=10, color="#176B45")
    ax = axes[2]
    ax.scatter(anchor_true_margin[anchor_ok], anchor_score[anchor_ok], c="#198754", s=31,
               alpha=0.8, edgecolors="white", linewidths=0.35, label="accepted wrong witnesses")
    ax.scatter(anchor_true_margin[~anchor_ok], anchor_score[~anchor_ok], c="#C23B4A", s=31,
               alpha=0.85, edgecolors="white", linewidths=0.35, label="rejected witnesses")
    ax.axvline(anchor_tau, color="#A33A45", lw=1.5, ls="--", label=r"$	au_g$")
    ax.axhline(anchor_tau, color="#A33A45", lw=1.0, ls=":")
    ax.fill_between([anchor_tau, max(float(anchor_true_margin.max()), anchor_tau + 0.2)],
                    anchor_tau, max(float(anchor_score.max()), anchor_tau + 0.2),
                    color="#FCE8E6", alpha=0.6)
    ax.set_title("C. Pointwise sufficient condition", loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(r"anchor true-class margin  $g_y-\max_{j\ne y}g_j$")
    ax.set_ylabel(r"score  $S_g(x,c)$ for current wrong class $c$")
    ax.text(0.04, 0.96, f"true margin > threshold: {int((anchor_true_margin > anchor_tau).sum())}/64",
            transform=ax.transAxes, va="top", fontsize=10)
    ax.text(0.04, 0.84, r"if margin $>\tau_g$, then $S_g(x,c)>\tau_g$ for every $c\ne y$",
            transform=ax.transAxes, va="top", fontsize=9.5)
    ax.grid(True, alpha=0.2)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Classification error and detector acceptance can coexist", fontsize=15, fontweight="bold")
    fig.text(0.5, -0.015, "Green = misclassified and accepted; red = rejected. 64 development IDs. Anchor trained on CIFAR-100: sample overlap limits generalization claims.",
             ha="center", fontsize=9, color="#4E5963")
    output = ROOT / "docs/studies/mechanisms/assets/adaptive_conflict_first_principles.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    print(output)


if __name__ == "__main__":
    main()
