"""Poster-grade 300 dpi PNG + SVG plotting for SpecDetective (80x200 cm vertical poster)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return [str(png_path), str(svg_path)]


def plot_accuracy_comparison(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    """Fig 1: Top-1 / Top-3 / Top-5 accuracy across all evaluated methods."""
    _configure_style()
    order = ["C1", "C2", "C3", "A3", "A2", "A1"]
    labels_map = {
        "C1": "C1\n纯大模型",
        "C2": "C2\nMetFrag 碎裂",
        "C3": "C3\nMetFrag+PCL\n(强基线)",
        "A3": "A3\n去类似物消融",
        "A2": "A2\n去知识消融",
        "A1": "A1\n谱探完整版",
    }
    methods = [m for m in order if m in summary and summary[m]["in_db_accuracy"]["n"] > 0]
    if not methods:
        return []

    x = np.arange(len(methods))
    width = 0.25
    top1 = [summary[m]["in_db_accuracy"]["top1"] * 100 for m in methods]
    top3 = [summary[m]["in_db_accuracy"]["top3"] * 100 for m in methods]
    top5 = [summary[m]["in_db_accuracy"]["top5"] * 100 for m in methods]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - width, top1, width, label="Top-1 命中率", color="#1F4E79", edgecolor="white")
    b2 = ax.bar(x, top3, width, label="Top-3 命中率", color="#2E75B6", edgecolor="white")
    b3 = ax.bar(x + width, top5, width, label="Top-5 命中率", color="#9DC3E6", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylabel("盲测鉴定准确率 (%)", fontsize=12, fontweight="bold")
    ax.set_title("新污染物盲测基准鉴定准确率对比 (InChIKey 前 14 位匹配)", fontsize=13.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([labels_map.get(m, m) for m in methods], fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=10)
    return _save_both(fig, out_dir, "fig1_accuracy_comparison")


def plot_trustworthiness_and_calibration(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    """Fig 2: Two-panel trustworthiness figure (Hallucination + Out-of-DB Rejection | Schymanski Calibration)."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Source violations and mass/structure checks have different denominators.
    bar_labels, bar_vals, bar_colors = [], [], []
    chemical = summary.get("C1", {}).get("c1_chemical_check") or {}
    invalid = chemical.get("unsupported_rate")
    if invalid is not None:
        bar_labels.append(f"C1 化学核验未通过\n(n={chemical['candidates']} 个候选)")
        bar_vals.append(invalid * 100)
        bar_colors.append("#C00000")
    if "A1" in summary:
        violation = summary["A1"]["hallucination_rate"]
        if violation is not None:
            n = summary["A1"]["candidate_provenance"]["submitted_peaks"]
            bar_labels.append(f"A1 候选来源违规\n(n={n} 个提交峰)")
            bar_vals.append(violation * 100)
            bar_colors.append("#2E7D32")
        out_rej = summary["A1"]["out_db_rejection"]
        if out_rej["rejection_rate_level4_5"] is not None:
            bar_labels.append(f"A1 库外拒识\n(n={out_rej['n']} 个有效峰)")
            bar_vals.append(out_rej["rejection_rate_level4_5"] * 100)
            bar_colors.append("#1F4E79")

    if bar_labels:
        x1 = np.arange(len(bar_labels))
        bars = ax1.bar(x1, bar_vals, width=0.52, color=bar_colors, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
            )
        ax1.set_xticks(x1)
        ax1.set_xticklabels(bar_labels, fontsize=9.5)
        ax1.set_ylim(0, 115)
        ax1.set_ylabel("比例 (%)", fontsize=11, fontweight="bold")
        ax1.set_title("(a) 候选核验与库外拒识（分母不同）", fontsize=12, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: Schymanski Level Calibration of A1
    cal = summary.get("A1", {}).get("schymanski_calibration_in_db", {})
    levels = [lv for lv in ("Level 2b", "Level 3", "Level 4", "Level 5") if lv in cal and cal[lv]["n"] > 0]
    if levels:
        x2 = np.arange(len(levels))
        w = 0.34
        t1 = [cal[lv]["top1"] * 100 for lv in levels]
        t5 = [cal[lv]["top5"] * 100 for lv in levels]
        counts = [cal[lv]["n"] for lv in levels]

        b1 = ax2.bar(x2 - w / 2, t1, w, label="真实 Top-1 准确率", color="#1F4E79")
        b2 = ax2.bar(x2 + w / 2, t5, w, label="真实 Top-5 准确率", color="#70AD47")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"{lv}\n(n={c})" for lv, c in zip(levels, counts)], fontsize=10)
        ax2.set_ylim(0, 115)
        ax2.set_ylabel("实际盲测准确率 (%)", fontsize=11, fontweight="bold")
        ax2.set_title("(b) A1 Schymanski 置信度分级校准", fontsize=12, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(frameon=False, loc="upper right", fontsize=9.5)
    else:
        ax2.text(0.5, 0.5, "尚无 A1 置信度分级数据", ha="center", va="center", fontsize=11)

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig2_trustworthiness_calibration")


def plot_category_breakdown(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    """Fig 3: Category & Ion-Mode Top-1 comparison (C3 vs A1)."""
    _configure_style()
    if "A1" not in summary or "C3" not in summary:
        return []

    a1_cat = summary["A1"].get("by_category_in_db", {})
    c3_cat = summary["C3"].get("by_category_in_db", {})
    cats = sorted(set(a1_cat.keys()) | set(c3_cat.keys()))
    if not cats:
        return []

    cat_cn = {
        "PFAS": "PFAS 全氟/多氟",
        "Pesticide": "农药",
        "Pharmaceutical": "药物",
        "Industrial_Environmental": "工业/环境化学品",
        "Other_Exposome": "其他暴露组",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [2.2, 1.0]})

    x = np.arange(len(cats))
    w = 0.35
    c3_v = [c3_cat.get(c, {}).get("top1", 0.0) * 100 for c in cats]
    a1_v = [a1_cat.get(c, {}).get("top1", 0.0) * 100 for c in cats]
    ns = [a1_cat.get(c, {}).get("n", 0) for c in cats]

    b1 = ax1.bar(x - w / 2, c3_v, w, label="C3 MetFrag+PCL 强基线", color="#A5A5A5")
    b2 = ax1.bar(x + w / 2, a1_v, w, label="A1 谱探智能体", color="#1F4E79")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{cat_cn.get(c, c)}\n(n={n})" for c, n in zip(cats, ns)], fontsize=9.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=11, fontweight="bold")
    ax1.set_title("(a) 按新污染物类别拆解", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right", fontsize=9.5)

    # Right panel: Ion mode breakdown
    pol_cn = {"POSITIVE": "正离子\n[M+H]+", "NEGATIVE": "负离子\n[M-H]-"}
    a1_pol = summary["A1"].get("by_polarity_in_db", {})
    c3_pol = summary["C3"].get("by_polarity_in_db", {})
    pols = [p for p in ("POSITIVE", "NEGATIVE") if p in a1_pol and p in c3_pol]
    xp = np.arange(len(pols))
    c3_p = [c3_pol.get(p, {}).get("top1", 0.0) * 100 for p in pols]
    a1_p = [a1_pol.get(p, {}).get("top1", 0.0) * 100 for p in pols]
    p_ns = [a1_pol.get(p, {}).get("n", 0) for p in pols]

    bp1 = ax2.bar(xp - w / 2, c3_p, w, label="C3", color="#A5A5A5")
    bp2 = ax2.bar(xp + w / 2, a1_p, w, label="A1", color="#1F4E79")
    for bars in (bp1, bp2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"{pol_cn[p]}\n(n={n})" for p, n in zip(pols, p_ns)], fontsize=9.5)
    ax2.set_ylim(0, 115)
    ax2.set_title("(b) 按离子模式拆解", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig3_category_polarity_breakdown")


def generate_all_figures(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    files: List[str] = []
    files.extend(plot_accuracy_comparison(summary, out_dir))
    if "A1" in summary:
        files.extend(plot_trustworthiness_and_calibration(summary, out_dir))
    # All accuracy panels use only peaks with a valid result for every displayed method.
    files.extend(plot_category_breakdown(summary, out_dir))
    return files
