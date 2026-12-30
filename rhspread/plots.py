"""7 张图：布防方式总览、规模扫描、网络结构、检测概率、估计噪声、预算曲线、传播过程。"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .network import KIND_NAMES_CN  # noqa: E402
from .placement import STRATEGIES, STRATEGY_NAMES_CN  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "none": "#9aa0a6",
    "uniform": "#e8710a",
    "random": "#f2b134",
    "degree": "#8e44ad",
    "pagerank": "#c2185b",
    "bridge": "#8d6e63",
    "traffic": "#2e9e5b",
    "betweenness": "#00897b",
    "risk": "#1f6feb",
    "greedy": "#0b3d91",
    "oracle": "#333333",
}
LABELS = {"none": "不布防", **STRATEGY_NAMES_CN}
SHORT = {
    "none": "不布防",
    "uniform": "均匀",
    "random": "随机",
    "degree": "度数",
    "pagerank": "PageRank",
    "bridge": "桥接",
    "traffic": "交互频率",
    "betweenness": "介数",
    "risk": "风险",
    "greedy": "贪心",
    "oracle": "Oracle",
}
MARKERS = {
    "none": "o",
    "uniform": "s",
    "random": "D",
    "degree": "^",
    "pagerank": "v",
    "bridge": "P",
    "traffic": "X",
    "betweenness": "<",
    "risk": "o",
    "greedy": "*",
    "oracle": "p",
}
# 折线图里放 7 条主线，其余策略在总览图与报告表格里
LINE_SET = ("none", "uniform", "traffic", "risk", "betweenness", "greedy", "oracle")
# 分组柱状图里放 6 种代表性策略
BAR_SET = ("risk", "betweenness", "greedy", "traffic", "uniform", "oracle")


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


def _line(ax, xs, ys, s, **kw):
    ax.plot(
        xs,
        ys,
        marker=MARKERS.get(s, "o"),
        ms=kw.pop("ms", 5),
        lw=kw.pop("lw", 1.8),
        color=COLORS[s],
        label=LABELS[s],
        **kw,
    )


def plot_strategy_compare(result: dict, out_dir: str) -> str:
    """主配置：11 种布防方式（含不布防）的被带偏比例 + 成本效益散点。"""
    head = result["headline"]
    order = ["none", *STRATEGIES]
    vals = np.array([head[s]["infected_fraction"] for s in order]) * 100
    ci = np.array([head[s]["_ci"]["infected_fraction"] for s in order]) * 100
    lat = np.array([head[s]["latency_overhead"] for s in order]) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})

    idx = np.argsort(vals)  # 被带偏少的排在上面
    y = np.arange(len(order))
    err = np.vstack([vals[idx] - ci[idx, 0], ci[idx, 1] - vals[idx]])
    colors = [COLORS[order[i]] for i in idx]
    bars = ax1.barh(y, vals[idx], color=colors, height=0.68, xerr=err, capsize=3, error_kw={"lw": 1.0, "ecolor": "#444"})
    for yi, i in zip(y, idx):
        s = order[i]
        ax1.text(vals[i] + (ci[i, 1] - vals[i]) + 0.6, yi, f"{vals[i]:.1f}%", va="center", fontsize=8.5,
                 fontweight="bold" if s in ("risk", "greedy") else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels([LABELS[order[i]] for i in idx], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(ci[:, 1]) * 1.16)
    _style(ax1, "被带偏比例（%，越低越好）", "", "主配置：10 种布防方式 + 不布防对照（误差棒为 95% 置信区间）")

    # 成本效益：横轴正常任务变慢，纵轴被带偏比例，左下更好
    for i, s in enumerate(order):
        ax2.scatter(lat[i], vals[i], s=70 if s in ("risk", "greedy", "betweenness") else 46,
                    color=COLORS[s], marker=MARKERS[s], zorder=3, edgecolors="white", linewidths=0.8)
    pos = {s: (lat[i], vals[i]) for i, s in enumerate(order)}
    # 几乎重合的点合并成一条标注，避免文字互相压住
    ann = [
        ("none", "不布防", (8, -3)),
        ("uniform", "均匀 / 随机 / 度数", (2, 13)),
        ("bridge", "桥接", (6, 4)),
        ("pagerank", "PageRank", (6, 4)),
        ("traffic", "交互频率", (6, 4)),
        ("betweenness", "介数", (6, 4)),
        ("risk", "风险 / oracle", (10, -2)),
        ("greedy", "贪心", (6, 4)),
    ]
    for s, text, off in ann:
        x_, y_ = pos[s]
        ax2.annotate(text, (x_, y_), textcoords="offset points", xytext=off, fontsize=8.5)
    # 帕累托前沿（被带偏与变慢都尽量小）
    pts = sorted(zip(lat, vals, order))
    front = []
    best_y = float("inf")
    for x_, y_, s_ in pts:
        if y_ < best_y:
            front.append((x_, y_))
            best_y = y_
    if len(front) >= 2:
        fx, fy = zip(*front)
        ax2.step(fx, fy, where="post", color="#888", ls="--", lw=1.1, zorder=1)
    ax2.set_xlim(0, max(lat) * 1.22)
    ax2.set_ylim(min(vals) - 3.5, max(vals) + 4.0)
    _style(ax2, "正常任务变慢（%，越低越好）", "被带偏比例（%）", "效果 vs 代价（左下更好，虚线为帕累托前沿）")
    return _save(fig, out_dir, "01_strategy_compare.png")


def plot_size_sweep(result: dict, out_dir: str) -> str:
    sweep = result["size_sweep"]
    ns = [int(x) for x in sweep["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for s in LINE_SET:
        ys = [sweep["by_n"][str(n)][s]["infected_fraction"] for n in ns]
        _line(ax1, ns, ys, s, ms=4)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns])
    _style(ax1, "智能体数量 N（对数轴）", "被带偏比例", "不同规模网络：谁挡下的传播更多")
    ax1.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    gain_r = [
        sweep["by_n"][str(n)]["uniform"]["infected_fraction"] - sweep["by_n"][str(n)]["risk"]["infected_fraction"]
        for n in ns
    ]
    gain_g = [
        sweep["by_n"][str(n)]["uniform"]["infected_fraction"] - sweep["by_n"][str(n)]["greedy"]["infected_fraction"]
        for n in ns
    ]
    width = 0.38
    x = np.arange(len(ns))
    ax2.bar(x - width / 2, gain_r, width, color=COLORS["risk"], label="均匀放 − 按风险放")
    ax2.bar(x + width / 2, gain_g, width, color=COLORS["greedy"], label="均匀放 − 贪心传播流量")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in ns])
    _style(ax2, "智能体数量 N", "被带偏比例多降多少（越大越好）", "贪心在 N≥24 保持优势；风险分在中等规模最大")
    ax2.legend(fontsize=8)
    return _save(fig, out_dir, "02_size_sweep.png")


def plot_network_kind(result: dict, out_dir: str) -> str:
    nk = result["network_kind"]
    kinds = list(nk["kinds"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    width = 0.13
    x = np.arange(len(kinds))
    for i, s in enumerate(BAR_SET):
        ys = [nk["by_kind"][k][s]["infected_fraction"] for k in kinds]
        ax1.bar(x + (i - (len(BAR_SET) - 1) / 2) * width, ys, width, color=COLORS[s], label=LABELS[s])
    base = [nk["by_kind"][k]["none"]["infected_fraction"] for k in kinds]
    ax1.plot(x, base, "k--", lw=1.2, label="不布防")
    ax1.set_xticks(x)
    ax1.set_xticklabels([KIND_NAMES_CN.get(k, k) for k in kinds])
    _style(ax1, "网络结构", "被带偏比例", "三种网络结构下，谁挡下的传播更多")
    ax1.set_ylim(0, max(base + [nk["by_kind"][k][s]["infected_fraction"] for k in kinds for s in BAR_SET]) * 1.36)
    ax1.legend(fontsize=8, ncol=4, loc="upper center")

    # 配对差值：均匀放 − 各策略（>0 表示该策略更好），带 95% CI
    cmp_set = ("risk", "betweenness", "greedy")
    w2 = 0.24
    for i, s in enumerate(cmp_set):
        diffs, lo, hi = [], [], []
        for k in kinds:
            p = nk["by_kind"][k]["_paired"][f"uniform_vs_{s}"]["infected_fraction"]
            diffs.append(100 * p["diff"])
            lo.append(100 * p["ci95"][0])
            hi.append(100 * p["ci95"][1])
        diffs, lo, hi = np.array(diffs), np.array(lo), np.array(hi)
        err = [diffs - lo, hi - diffs]
        ax2.bar(x + (i - 1) * w2, diffs, w2, color=COLORS[s], yerr=err, capsize=3, label=f"均匀放 − {LABELS[s]}")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([KIND_NAMES_CN.get(k, k) for k in kinds])
    _style(ax2, "网络结构", "均匀放 − 策略（pp，越大越好）", "各策略比均匀放低多少（95% 置信区间）")
    ax2.legend(fontsize=7.5, loc="upper right")
    return _save(fig, out_dir, "03_network_kind.png")


def plot_hidden(result: dict, out_dir: str) -> str:
    hid = result["hidden"]
    deltas = [float(x) for x in hid["values"]]
    strategies = ("risk", "betweenness", "greedy", "traffic", "uniform")
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    width = 0.15
    x = np.arange(len(deltas))
    for i, s in enumerate(strategies):
        ys = [hid["by_detect"][str(d)][s]["infected_fraction"] for d in deltas]
        ax.bar(x + (i - (len(strategies) - 1) / 2) * width, ys, width, color=COLORS[s], label=LABELS[s])
    base = [hid["by_detect"][str(d)]["none"]["infected_fraction"] for d in deltas]
    ax.plot(x, base, "k--", lw=1.2, label="不布防")
    ax.set_xticks(x)
    ax.set_xticklabels([f"δ = {d}\n{'隐藏型' if d < 0.3 else '中等' if d < 0.7 else '明显型'}" for d in deltas])
    _style(ax, "验证者的检测概率 δ", "被带偏比例", "检测率越低，各放法越趋同：检测是前置条件")
    ax.set_ylim(0, max(base) * 1.28)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    return _save(fig, out_dir, "04_hidden_vs_visible.png")


def plot_noise(result: dict, out_dir: str) -> str:
    noise = result["noise"]
    sigmas = [float(x) for x in noise["values"]]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for s in ("traffic", "risk", "betweenness", "greedy", "oracle", "uniform"):
        ys = [noise["by_sigma"][str(v)][s]["infected_fraction"] for v in sigmas]
        _line(ax, sigmas, ys, s, ms=4)
    base = noise["by_sigma"][str(sigmas[0])]["none"]["infected_fraction"]
    ax.axhline(base, color=COLORS["none"], ls="--", lw=1.2, label="不布防")
    _style(ax, "历史日志的特征噪声 σ", "被带偏比例", "日志越糊，风险分越退化；贪心与介数更稳")
    lows = [
        noise["by_sigma"][str(v)][k]["infected_fraction"]
        for v in sigmas
        for k in ("risk", "traffic", "betweenness", "greedy", "oracle", "uniform")
    ]
    ax.set_ylim(min(lows) - 0.075, max(lows + [base]) + 0.03)
    ax.legend(fontsize=7.5, ncol=4, loc="lower center", frameon=False)
    return _save(fig, out_dir, "05_noise.png")


def plot_budget(result: dict, out_dir: str) -> str:
    bud = result["budget"]
    fracs = [float(x) for x in bud["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in LINE_SET:
        ys = [bud["by_frac"][str(f)][s]["infected_fraction"] for f in fracs]
        _line(ax1, [f * 100 for f in fracs], ys, s, ms=4)
    _style(ax1, "验证者预算（占全部连线的 %）", "被带偏比例", "预算越多，各放法都变好；贪心始终最低")
    ax1.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    for s in ("risk", "greedy", "traffic", "uniform"):
        ys = [bud["by_frac"][str(f)][s]["latency_overhead"] * 100 for f in fracs]
        _line(ax2, [f * 100 for f in fracs], ys, s, ms=4)
    _style(ax2, "验证者预算（占全部连线的 %）", "正常任务变慢（%）", "代价：压在忙线上的放法稍慢一点")
    ax2.legend(fontsize=8)
    return _save(fig, out_dir, "06_budget.png")


def plot_dynamics(result: dict, out_dir: str) -> str:
    dyn = result["dynamics"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for s in ("none", "greedy", "risk", "uniform"):
        curve = dyn["curves"][s]
        ax.plot(range(len(curve)), [v * 100 for v in curve], marker="o", ms=3, lw=1.8, color=COLORS[s], label=LABELS[s])
    _style(ax, "传播轮次", "被带偏比例（%）", "传播过程：每一轮多传染多少")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, "07_dynamics.png")


def make_all_figures(result: dict, out_dir: str) -> dict:
    return {
        "strategy_compare": plot_strategy_compare(result, out_dir),
        "size_sweep": plot_size_sweep(result, out_dir),
        "network_kind": plot_network_kind(result, out_dir),
        "hidden": plot_hidden(result, out_dir),
        "noise": plot_noise(result, out_dir),
        "budget": plot_budget(result, out_dir),
        "dynamics": plot_dynamics(result, out_dir),
    }
