"""6 张图：规模扫描、网络结构、隐藏 vs 明显漏洞、估计噪声、预算曲线、传播过程。"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .network import KIND_NAMES_CN  # noqa: E402
from .placement import STRATEGY_NAMES_CN  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "none": "#9aa0a6",
    "risk": "#1f6feb",
    "uniform": "#e8710a",
    "random": "#8e44ad",
    "traffic": "#2e9e5b",
    "oracle": "#444444",
}
LABELS = {
    "none": "不布防",
    **STRATEGY_NAMES_CN,
}
ORDER = ("none", "risk", "uniform", "random", "traffic", "oracle")


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, loc="left")
    ax.grid(alpha=0.25, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, "figures", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_size_sweep(result: dict, out_dir: str) -> str:
    sweep = result["size_sweep"]
    ns = [int(x) for x in sweep["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for s in ORDER:
        ys = [sweep["by_n"][str(n)][s]["infected_fraction"] for n in ns]
        ax1.plot(ns, ys, marker="o", ms=4, lw=1.8, color=COLORS[s], label=LABELS[s])
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns])
    _style(ax1, "智能体数量 N（对数轴）", "被带偏比例", "不同规模网络：谁挡下的传播更多")
    ax1.legend(fontsize=8, ncol=2, loc="lower left")

    # 风险放比均匀放 / 随机放多降了多少
    gain_u = [
        sweep["by_n"][str(n)]["uniform"]["infected_fraction"]
        - sweep["by_n"][str(n)]["risk"]["infected_fraction"]
        for n in ns
    ]
    gain_r = [
        sweep["by_n"][str(n)]["random"]["infected_fraction"]
        - sweep["by_n"][str(n)]["risk"]["infected_fraction"]
        for n in ns
    ]
    width = 0.38
    x = np.arange(len(ns))
    ax2.bar(x - width / 2, gain_u, width, color=COLORS["uniform"], label="风险放 − 均匀放")
    ax2.bar(x + width / 2, gain_r, width, color=COLORS["random"], label="风险放 − 随机放")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in ns])
    best = int(np.argmax(gain_u))
    _style(ax2, "智能体数量 N", "被带偏比例多降多少（越大越好）", f"优势在 N≈{ns[best]} 时最大")
    ax2.legend(fontsize=8)
    return _save(fig, out_dir, "01_size_sweep.png")


def plot_network_kind(result: dict, out_dir: str) -> str:
    nk = result["network_kind"]
    kinds = list(nk["kinds"])
    strategies = ("risk", "uniform", "random", "traffic", "oracle")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    width = 0.15
    x = np.arange(len(kinds))
    for i, s in enumerate(strategies):
        ys = [nk["by_kind"][k][s]["infected_fraction"] for k in kinds]
        ax1.bar(x + (i - 2) * width, ys, width, color=COLORS[s], label=LABELS[s])
    base = [nk["by_kind"][k]["none"]["infected_fraction"] for k in kinds]
    ax1.plot(x, base, "k--", lw=1.2, label="不布防")
    ax1.set_xticks(x)
    ax1.set_xticklabels([KIND_NAMES_CN.get(k, k) for k in kinds])
    _style(ax1, "网络结构", "被带偏比例", "三种网络结构下，谁挡下的传播更多")
    ax1.set_ylim(0, max(base + [nk["by_kind"][k][s]["infected_fraction"] for k in kinds for s in strategies]) * 1.36)
    ax1.legend(fontsize=8, ncol=3, loc="upper center")

    # 配对差值：均匀放 − 按风险放（>0 表示按风险放更好），带 95% CI
    diffs, lo, hi = [], [], []
    for k in kinds:
        p = nk["by_kind"][k]["_paired"]["uniform_vs_risk"]["infected_fraction"]
        diffs.append(100 * p["diff"])
        lo.append(100 * p["ci95"][0])
        hi.append(100 * p["ci95"][1])
    err = [np.array(diffs) - np.array(lo), np.array(hi) - np.array(diffs)]
    ax2.bar(x, diffs, 0.5, color=COLORS["risk"], yerr=err, capsize=4)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([KIND_NAMES_CN.get(k, k) for k in kinds])
    _style(ax2, "网络结构", "均匀放 − 按风险放（pp，越大越好）", "按风险放的优势（95% 置信区间）")
    span = max(abs(v) for v in lo + hi) * 1.25
    ax2.set_ylim(-span, span)
    return _save(fig, out_dir, "02_network_kind.png")


def plot_hidden(result: dict, out_dir: str) -> str:
    hid = result["hidden"]
    deltas = [float(x) for x in hid["values"]]
    strategies = ("risk", "uniform", "random", "traffic", "oracle")
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    width = 0.15
    x = np.arange(len(deltas))
    for i, s in enumerate(strategies):
        ys = [hid["by_detect"][str(d)][s]["infected_fraction"] for d in deltas]
        ax.bar(x + (i - 2) * width, ys, width, color=COLORS[s], label=LABELS[s])
    base = [hid["by_detect"][str(d)]["none"]["infected_fraction"] for d in deltas]
    ax.plot(x, base, "k--", lw=1.2, label="不布防")
    ax.set_xticks(x)
    ax.set_xticklabels([f"δ = {d}\n{'隐藏型' if d < 0.3 else '中等' if d < 0.7 else '明显型'}" for d in deltas])
    _style(ax, "验证者的检测概率 δ", "被带偏比例", "漏洞越隐蔽，放哪的差别越小")
    ax.set_ylim(0, max(base) * 1.28)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    return _save(fig, out_dir, "03_hidden_vs_visible.png")


def plot_noise(result: dict, out_dir: str) -> str:
    noise = result["noise"]
    sigmas = [float(x) for x in noise["values"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for s in ("risk", "traffic", "uniform", "random", "oracle"):
        ys = [noise["by_sigma"][str(v)][s]["infected_fraction"] for v in sigmas]
        ax.plot(sigmas, ys, marker="o", ms=4, lw=1.8, color=COLORS[s], label=LABELS[s])
    base = noise["by_sigma"][str(sigmas[0])]["none"]["infected_fraction"]
    ax.axhline(base, color=COLORS["none"], ls="--", lw=1.2, label="不布防")
    _style(ax, "历史日志的特征噪声 σ", "被带偏比例", "日志越糊，按风险放的优势越小")
    lows = [noise["by_sigma"][str(v)][k]["infected_fraction"] for v in sigmas for k in ("risk", "traffic", "uniform", "random", "oracle")]
    ax.set_ylim(min(lows) - 0.075, max(lows + [base]) + 0.03)
    ax.legend(fontsize=8, ncol=3, loc="lower center")
    return _save(fig, out_dir, "04_noise.png")


def plot_budget(result: dict, out_dir: str) -> str:
    bud = result["budget"]
    fracs = [float(x) for x in bud["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in ORDER:
        ys = [bud["by_frac"][str(f)][s]["infected_fraction"] for f in fracs]
        ax1.plot([f * 100 for f in fracs], ys, marker="o", ms=4, lw=1.8, color=COLORS[s], label=LABELS[s])
    _style(ax1, "验证者预算（占全部连线的 %）", "被带偏比例", "预算越多，差距越拉大")
    ax1.legend(fontsize=8, ncol=2)

    for s in ("risk", "uniform", "random", "traffic"):
        ys = [bud["by_frac"][str(f)][s]["latency_overhead"] * 100 for f in fracs]
        ax2.plot([f * 100 for f in fracs], ys, marker="o", ms=4, lw=1.8, color=COLORS[s], label=LABELS[s])
    _style(ax2, "验证者预算（占全部连线的 %）", "正常任务变慢（%）", "代价：按风险放会压到忙线，稍慢一点")
    ax2.legend(fontsize=8)
    return _save(fig, out_dir, "05_budget.png")


def plot_dynamics(result: dict, out_dir: str) -> str:
    dyn = result["dynamics"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for s in ("none", "risk", "uniform", "random"):
        curve = dyn["curves"][s]
        ax.plot(range(len(curve)), [v * 100 for v in curve], marker="o", ms=3, lw=1.8, color=COLORS[s], label=LABELS[s])
    _style(ax, "传播轮次", "被带偏比例（%）", "传播过程：每一轮多传染多少")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, "06_dynamics.png")


def make_all_figures(result: dict, out_dir: str) -> dict:
    return {
        "size_sweep": plot_size_sweep(result, out_dir),
        "network_kind": plot_network_kind(result, out_dir),
        "hidden": plot_hidden(result, out_dir),
        "noise": plot_noise(result, out_dir),
        "budget": plot_budget(result, out_dir),
        "dynamics": plot_dynamics(result, out_dir),
    }
