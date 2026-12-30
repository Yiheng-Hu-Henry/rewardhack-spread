"""Publication-style figures (NeurIPS / ICML look) for the rhspread benchmark.

Design rules
------------
* English labels, Arial typography, mathtext in the same face.
* Colour-blind-safe Okabe-Ito palette; baseline heuristics in greys, our
  propagation-aware placements in saturated colours (risk = blue, greedy = vermillion,
  betweenness = green, oracle = black, uniform = sky blue).
* Panel tags (a)/(b)/(c), 95% CI whiskers or bands, direct annotations for key numbers,
  no chartjunk (top/right spines off, light grid, frame-less legends), 300 dpi PNG.
"""

from __future__ import annotations

import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .placement import STRATEGIES  # noqa: E402


def _first_available(names: tuple[str, ...]) -> str:
    """Pick the first installed font family (Arial -> Liberation Sans -> DejaVu Sans)."""
    log = logging.getLogger("matplotlib.font_manager")
    old_level = log.level
    log.setLevel(logging.ERROR)
    try:
        for name in names:
            try:
                font_manager.findfont(name, fallback_to_default=False)
                return name
            except Exception:  # noqa: BLE001
                continue
    finally:
        log.setLevel(old_level)
    return "DejaVu Sans"


_PRIMARY = _first_available(("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"))
_SANS = [_PRIMARY] + [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f != _PRIMARY]

# --------------------------------------------------------------------------- style
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": _SANS,
        "mathtext.fontset": "custom",
        "mathtext.rm": _PRIMARY,
        "mathtext.it": f"{_PRIMARY}:italic",
        "mathtext.bf": f"{_PRIMARY}:bold",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 5.0,
        "axes.labelsize": 8.3,
        "axes.labelpad": 3.0,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#3A3A3A",
        "axes.labelcolor": "#1A1A1A",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.color": "#3A3A3A",
        "ytick.color": "#3A3A3A",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "legend.handlelength": 1.7,
        "legend.labelspacing": 0.32,
        "legend.borderaxespad": 0.3,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.linewidth": 1.4,
        "lines.markersize": 3.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C = {
    "none": "#5A5A5A",
    "uniform": "#56B4E9",
    "random": "#C4C4C4",
    "degree": "#A8A8A8",
    "pagerank": "#7A7A7A",
    "bridge": "#9E9E9E",
    "traffic": "#CC79A7",
    "betweenness": "#009E73",
    "risk": "#0072B2",
    "mincut": "#E69F00",
    "greedy": "#D55E00",
    "celf": "#7B3294",
    "oracle": "#1A1A1A",
}
SHORT = {
    "none": "No defense",
    "uniform": "Uniform",
    "random": "Random",
    "degree": "Degree",
    "pagerank": "PageRank",
    "bridge": "Bridge-only",
    "traffic": "Traffic-only",
    "betweenness": "Betweenness",
    "risk": "Risk (ours)",
    "mincut": "Min-cut",
    "greedy": "Greedy (ours)",
    "celf": "CELF blocking",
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
    "mincut": "h",
    "greedy": "*",
    "celf": ">",
    "oracle": "D",
}
LINESTYLE = {"none": (0, (4.0, 2.2)), "oracle": (0, (1.2, 1.6)), "random": (0, (4.0, 2.2))}
KIND_LABELS = {"community": "Community", "small_world": "Small-world", "scale_free": "Scale-free"}
LINE_SET = ("none", "uniform", "traffic", "risk", "betweenness", "greedy", "oracle")
OURS = ("risk", "greedy")


# --------------------------------------------------------------------------- helpers
def _clean(ax, grid: str | None = "y") -> None:
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color="#DDDDDD", lw=0.55, zorder=0)
    ax.set_axisbelow(True)


def _save(fig, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, "figures", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def _v(setting: dict, s: str, key: str = "infected_fraction") -> float:
    return 100.0 * setting[s][key]


def _ci(setting: dict, s: str, key: str = "infected_fraction") -> tuple[float, float]:
    lo, hi = setting[s]["_ci"][key]
    return 100.0 * lo, 100.0 * hi


def _line(ax, xs, ys, s: str, *, lw: float = 1.5, ms: float | None = None, label: bool = True, z: float = 3.0, **kw):
    ax.plot(
        xs,
        ys,
        color=C[s],
        ls=LINESTYLE.get(s, "-"),
        lw=lw,
        marker=MARKERS.get(s, "o"),
        ms=(6.2 if s == "greedy" else 3.8) if ms is None else ms,
        mfc=C[s],
        mec="white" if s in OURS else C[s],
        mew=0.6 if s in OURS else 0.0,
        label=SHORT[s] if label else None,
        zorder=z,
        **kw,
    )


def _dot_whisker(ax, x: float, y: float, lo: float, hi: float, color: str, filled: bool = True,
                 ms: float = 4.4, lw: float = 1.15, cap: float = 0.08) -> None:
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=2)
    ax.plot([lo, lo], [y - cap, y + cap], color=color, lw=lw, zorder=2)
    ax.plot([hi, hi], [y - cap, y + cap], color=color, lw=lw, zorder=2)
    ax.plot([x], [y], "o", ms=ms, mfc=color if filled else "white",
            mec="white" if filled else color, mew=0.7 if filled else 1.2, zorder=4)


def _paired(setting: dict, a: str, b: str) -> tuple[float, float, float]:
    p = setting["_paired"][f"{a}_vs_{b}"]["infected_fraction"]
    return 100.0 * p["diff"], 100.0 * p["ci95"][0], 100.0 * p["ci95"][1]


# --------------------------------------------------------------------------- fig 1
def plot_strategy_compare(result: dict, out_dir: str) -> str:
    """Main comparison: (a) infected fraction with 95% CI, (b) effect vs. latency, (c) paired diffs."""
    head = result["headline"]
    budget = int(round(100 * result["config"]["budget_frac"]))
    order = ["none", *STRATEGIES]
    val = {s: _v(head, s) for s in order}
    ci = {s: _ci(head, s) for s in order}
    lat = {s: 100.0 * head[s]["latency_overhead"] for s in order}
    ranked = sorted(order, key=lambda s: val[s])

    fig = plt.figure(figsize=(7.4, 5.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.035, wspace=0.05, hspace=0.06)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # ---- (a) lollipop + 95% CI -------------------------------------------------
    x0 = np.floor(min(ci[s][0] for s in order) / 5.0) * 5.0 - 1.0
    y = np.arange(len(ranked))
    for yi, s in zip(y, ranked):
        v, (lo, hi) = val[s], ci[s]
        ours = s in OURS
        ax_a.hlines(yi, x0, v, color=C[s], alpha=0.30, lw=2.3, zorder=1)
        ax_a.plot([lo, hi], [yi, yi], color=C[s], lw=1.25, zorder=2)
        for xe in (lo, hi):
            ax_a.plot([xe, xe], [yi - 0.13, yi + 0.13], color=C[s], lw=1.0, zorder=2)
        ax_a.plot(v, yi, "o", ms=5.8 if ours else 4.6, mfc=C[s], mec="white", mew=0.8, zorder=3)
        ax_a.text(hi + 0.55, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.5,
                  fontweight="bold" if ours else "normal", color="#1A1A1A")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT[s] for s in ranked])
    for lbl, s in zip(ax_a.get_yticklabels(), ranked):
        if s in OURS:
            lbl.set_fontweight("bold")
            lbl.set_color(C[s])
    ax_a.set_ylim(len(ranked) - 0.45, -0.95)
    xmax = max(71.5, max(ci[s][1] for s in order) + 4.0)
    ax_a.set_xlim(x0, xmax)
    ax_a.set_xticks(np.arange(np.ceil(x0 / 5.0) * 5.0, xmax + 0.01, 5.0))
    ax_a.axvline(val["uniform"], color=C["uniform"], lw=1.0, ls=(0, (4, 2)), zorder=0)
    ax_a.text(val["uniform"] - 0.45, -0.55, f"uniform {val['uniform']:.1f}%", ha="right", va="center",
              fontsize=6.9, color="#2B7BB9")
    ax_a.set_xlabel("Infected agents (%), 95% CI  —  lower is better (axis starts at 40%)")
    _clean(ax_a, "x")
    ax_a.set_title(f"(a)  Infected fraction at a {budget}% edge budget")

    # ---- (b) effect vs latency --------------------------------------------------
    pts = sorted((lat[s], val[s]) for s in order)
    front, best = [], float("inf")
    for x_, y_ in pts:
        if y_ < best - 1e-9:
            front.append((x_, y_))
            best = y_
    fx, fy = zip(*front)
    ax_b.plot(fx, fy, drawstyle="steps-post", color="#9A9A9A", ls=(0, (3, 2)), lw=1.0, zorder=1)
    for s in order:
        ours = s in OURS
        ax_b.scatter(lat[s], val[s], s=64 if ours else (42 if s in ("betweenness", "oracle", "uniform") else 28),
                     color=C[s], marker=MARKERS[s], edgecolors="white", linewidths=0.8, zorder=4)
    ax_b.text(0.35, 64.9, "Pareto frontier", fontsize=6.4, color="#8A8A8A", style="italic")
    ax_b.annotate("No defense", (lat["none"], val["none"]), xytext=(7, -1), textcoords="offset points",
                  fontsize=6.9, va="center")
    ax_b.annotate("Uniform · Random · Degree", (lat["uniform"], val["uniform"]), xytext=(0, 12),
                  textcoords="offset points", ha="center", fontsize=6.7,
                  arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.5, shrinkA=0, shrinkB=3))
    ax_b.annotate("Bridge-only", (lat["bridge"], val["bridge"]), xytext=(-7, 1), textcoords="offset points",
                  ha="right", va="center", fontsize=6.7)
    ax_b.annotate("PageRank", (lat["pagerank"], val["pagerank"]), xytext=(-7, -1), textcoords="offset points",
                  ha="right", va="center", fontsize=6.7)
    ax_b.annotate("Traffic-only", (lat["traffic"], val["traffic"]), xytext=(0, 8), textcoords="offset points",
                  ha="center", va="bottom", fontsize=6.7)
    ax_b.annotate("Risk / Oracle", (lat["risk"], val["risk"]), xytext=(8, 3), textcoords="offset points",
                  ha="left", va="center", fontsize=6.7,
                  arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.5, shrinkA=0, shrinkB=3))
    ax_b.annotate("Betweenness", (lat["betweenness"], val["betweenness"]), xytext=(-7, -5),
                  textcoords="offset points", ha="right", va="top", fontsize=6.7)
    ax_b.annotate("Greedy (ours)", (lat["greedy"], val["greedy"]), xytext=(0, -10), textcoords="offset points",
                  ha="center", va="top", fontsize=7.0, fontweight="bold", color=C["greedy"])
    ax_b.annotate("Min-cut", (lat["mincut"], val["mincut"]), xytext=(0, 9), textcoords="offset points",
                  ha="center", va="bottom", fontsize=6.7, color=C["mincut"])
    ax_b.annotate("CELF", (lat["celf"], val["celf"]), xytext=(8, 0), textcoords="offset points",
                  ha="left", va="center", fontsize=6.7, color=C["celf"])
    lat_arr = np.array([lat[s] for s in order])
    val_arr = np.array([val[s] for s in order])
    ax_b.set_xlim(min(-0.6, lat_arr.min() - 0.6), max(13.6, lat_arr.max() * 1.16 + 0.8))
    ax_b.set_ylim(min(42.3, val_arr.min() - 2.4), max(69.8, val_arr.max() + 3.2))
    ax_b.set_xticks(np.arange(0, ax_b.get_xlim()[1] + 0.01, 3.0))
    ax_b.set_yticks(np.arange(np.ceil(ax_b.get_ylim()[0] / 5.0) * 5.0, ax_b.get_ylim()[1] + 0.01, 5.0))
    ax_b.set_xlabel("Latency overhead on normal tasks (%)")
    ax_b.set_ylabel("Infected agents (%)")
    _clean(ax_b, "both")
    ax_b.set_title("(b)  Effect vs. latency cost (lower-left is better)")

    # ---- (c) paired forest -------------------------------------------------------
    rows = [
        ("Uniform − Greedy", "uniform_vs_greedy", "greedy"),
        ("Uniform − Betweenness", "uniform_vs_betweenness", "betweenness"),
        ("Uniform − Oracle", "uniform_vs_oracle", "oracle"),
        ("Uniform − Risk", "uniform_vs_risk", "risk"),
        ("Greedy − Risk", "greedy_vs_risk", "greedy"),
        ("Betweenness − Risk", "betweenness_vs_risk", "betweenness"),
        ("Oracle − Risk", "oracle_vs_risk", "oracle"),
        ("Greedy − CELF", "greedy_vs_celf", "celf"),
        ("Uniform − Min-cut", "uniform_vs_mincut", "mincut"),
    ]
    data = []
    for label, key, s in rows:
        a, b = key.split("_vs_")
        d, lo, hi = _paired(head, a, b)
        data.append((label, s, d, lo, hi))
    data.sort(key=lambda r: -r[2])
    yc = np.arange(len(data))
    for yi, (label, s, d, lo, hi) in zip(yc, data):
        sig = lo > 0 or hi < 0
        _dot_whisker(ax_c, d, yi, lo, hi, C[s], filled=sig)
        txt = f"{d:+.1f}" + ("" if sig else "  n.s.")
        ax_c.text(max(hi, 0.0) + 0.55, yi, txt, va="center", ha="left", fontsize=6.7,
                  color="#1A1A1A" if sig else "#7A7A7A")
    ax_c.axvline(0.0, color="#3A3A3A", lw=0.8, zorder=1)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in data])
    ax_c.set_ylim(len(data) - 0.4, -0.6)
    lo_min = min(r[3] for r in data)
    hi_max = max(r[4] for r in data)
    ax_c.set_xlim(lo_min - 2.2, hi_max + 5.2)
    ax_c.set_xticks([-10, -5, 0, 5, 10, 15, 20])
    ax_c.set_xlabel("Paired difference in infected agents (pp)  —  > 0: first-named strategy infects more")
    _clean(ax_c, "x")
    ax_c.set_title("(c)  Paired differences (shared networks, seeds, random stream)")
    return _save(fig, out_dir, "01_strategy_compare.png")


# --------------------------------------------------------------------------- fig 2
def plot_size_sweep(result: dict, out_dir: str) -> str:
    sweep = result["size_sweep"]
    ns = [int(x) for x in sweep["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.42, 1.0]})
    fig.get_layout_engine().set(w_pad=0.035, wspace=0.05)

    xpos = np.arange(len(ns))
    for s in LINE_SET:
        ys = [_v(sweep["by_n"][str(n)], s) for n in ns]
        _line(ax1, xpos, ys, s, lw=1.55 if s in OURS else 1.25, z=4 if s in OURS else 3)
    ax1.set_xticks(xpos)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlim(-0.3, len(ns) - 0.7)
    allv = [_v(sweep["by_n"][str(n)], s) for s in LINE_SET for n in ns]
    ax1.set_ylim(min(36.0, min(allv) - 2.5), max(74.0, max(allv) + 4.0))
    ax1.set_xlabel("Number of agents $N$")
    ax1.set_ylabel("Infected agents (%)")
    _clean(ax1, "y")
    ax1.set_title("(a)  Infected fraction across network sizes")

    w = 0.38
    x = np.arange(len(ns))
    hi_top = 0.0
    for off, s, name in ((-w / 2, "risk", "Uniform − Risk"), (w / 2, "greedy", "Uniform − Greedy")):
        d, lo, hi = [], [], []
        for n in ns:
            dd, l_, h_ = _paired(sweep["by_n"][str(n)], "uniform", s)
            d.append(dd)
            lo.append(l_)
            hi.append(h_)
        d, lo, hi = np.array(d), np.array(lo), np.array(hi)
        ax2.bar(x + off, d, w * 0.9, color=C[s], label=name, zorder=2)
        ax2.errorbar(x + off, d, yerr=[d - lo, hi - d], fmt="none", ecolor="#3A3A3A",
                     elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
        hi_top = max(hi_top, float(hi.max()))
        for xi, d_, h_ in zip(x + off, d, hi):
            ax2.text(xi, h_ + 0.55, f"{d_:+.1f}", ha="center", va="bottom", fontsize=5.9, color="#333333")
    ax2.axhline(0.0, color="#3A3A3A", lw=0.8, zorder=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in ns])
    ax2.set_ylim(min(-2.6, min(-0.1, 0.0) - 2.0), max(20.5, hi_top + 2.6))
    ax2.set_xlabel("Number of agents $N$")
    ax2.set_ylabel("Uniform − strategy (pp)")
    _clean(ax2, "y")
    ax2.legend(loc="upper left", fontsize=6.9, handlelength=1.1, borderaxespad=0.1)
    ax2.set_title("(b)  Advantage over uniform")

    handles, labels = ax1.get_legend_handles_labels()
    order = [labels.index(SHORT[s]) for s in LINE_SET]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
               ncol=7, fontsize=7.0, handlelength=1.5, columnspacing=1.0, borderaxespad=0.0)
    return _save(fig, out_dir, "02_size_sweep.png")


# --------------------------------------------------------------------------- fig 3
def plot_network_kind(result: dict, out_dir: str) -> str:
    nk = result["network_kind"]
    kinds = list(nk["kinds"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.get_layout_engine().set(w_pad=0.035, wspace=0.05)

    bars = ("uniform", "risk", "betweenness", "greedy", "oracle")
    nb = len(bars)
    w = 0.15
    x = np.arange(len(kinds))
    for i, s in enumerate(bars):
        vals = np.array([_v(nk["by_kind"][k], s) for k in kinds])
        los = np.array([_ci(nk["by_kind"][k], s)[0] for k in kinds])
        his = np.array([_ci(nk["by_kind"][k], s)[1] for k in kinds])
        xs = x + (i - (nb - 1) / 2) * w
        ax1.bar(xs, vals, w * 0.88, color=C[s], label=SHORT[s], zorder=2)
        ax1.errorbar(xs, vals, yerr=[vals - los, his - vals], fmt="none", ecolor="#3A3A3A",
                     elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=3)
        for xi, v, hi in zip(xs, vals, his):
            ax1.text(xi, hi + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9, color="#333333",
                     rotation=90, zorder=5, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
    for k, xi in zip(kinds, x):
        base = _v(nk["by_kind"][k], "none")
        ax1.hlines(base, xi - 0.44, xi + 0.44, color=C["none"], lw=1.0, ls=(0, (3, 2)), zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([KIND_LABELS.get(k, k) for k in kinds])
    hi_all = max(_ci(nk["by_kind"][k], s)[1] for k in kinds for s in bars)
    ytop = max(86.0, hi_all + 14.0)
    ax1.set_ylim(0, ytop)
    ax1.set_yticks(np.arange(0, ytop + 0.01, 10.0))
    ax1.set_ylabel("Infected agents (%)")
    _clean(ax1, "y")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[s]) for s in bars]
    handles.append(Line2D([0], [0], color=C["none"], lw=1.0, ls=(0, (3, 2))))
    labels = [SHORT[s] for s in bars] + ["No defense"]
    ax1.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=6,
               fontsize=6.6, handlelength=1.0, columnspacing=0.75, handletextpad=0.4, borderaxespad=0.0)
    ax1.set_title("(a)  Infected fraction by network structure")

    cmp_set = ("risk", "betweenness", "greedy")
    offs = {"risk": 0.24, "betweenness": 0.0, "greedy": -0.24}
    lo_min, hi_max = 0.0, 0.0
    for s in cmp_set:
        for k in kinds:
            d, lo, hi = _paired(nk["by_kind"][k], "uniform", s)
            lo_min, hi_max = min(lo_min, lo), max(hi_max, hi)
            y = kinds.index(k) + offs[s]
            sig = lo > 0 or hi < 0
            _dot_whisker(ax2, d, y, lo, hi, C[s], filled=sig)
            ax2.text(max(hi, 0.0) + 0.5, y, f"{d:+.1f}" + ("" if sig else " n.s."), va="center",
                     ha="left", fontsize=6.5, color="#1A1A1A" if sig else "#7A7A7A")
    ax2.axvline(0.0, color="#3A3A3A", lw=0.8, zorder=1)
    ax2.set_yticks(range(len(kinds)))
    ax2.set_yticklabels([KIND_LABELS.get(k, k) for k in kinds])
    ax2.set_ylim(len(kinds) - 0.45, -0.75)
    xmin2, xmax2 = min(-4.6, lo_min - 1.5), max(22.0, hi_max + 5.5)
    ax2.set_xlim(xmin2, xmax2)
    ax2.set_xticks(np.arange(np.ceil(xmin2 / 4.0) * 4.0, xmax2 + 0.01, 4.0))
    ax2.set_xlabel("Uniform − strategy (pp; > 0: strategy is better)")
    _clean(ax2, "x")
    ax2.legend([Line2D([0], [0], marker="o", ls="", color=C[s], ms=4.2) for s in cmp_set],
               [SHORT[s] for s in cmp_set], loc="upper center", bbox_to_anchor=(0.5, 1.005),
               ncol=3, fontsize=6.8, handlelength=0.9, columnspacing=1.0, handletextpad=0.35,
               borderaxespad=0.0)
    ax2.set_title("(b)  Advantage over uniform (95% CI)")
    return _save(fig, out_dir, "03_network_kind.png")


# --------------------------------------------------------------------------- fig 4
def plot_hidden(result: dict, out_dir: str) -> str:
    hid = result["hidden"]
    deltas = [float(x) for x in hid["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.get_layout_engine().set(w_pad=0.035, wspace=0.05)

    series = ("none", "uniform", "risk", "betweenness", "greedy", "oracle")
    for s in series:
        ys = [_v(hid["by_detect"][str(d)], s) for d in deltas]
        _line(ax1, deltas, ys, s, lw=1.55 if s in OURS else 1.25, z=4 if s in OURS else 3)
    ax1.set_xticks(deltas)
    ax1.set_xticklabels([f"{d:g}" for d in deltas])
    ax1.set_xlim(0.14, 0.91)
    allv = [_v(hid["by_detect"][str(d)], s) for d in deltas for s in series]
    ymin4, ymax4 = min(34.0, min(allv) - 2.0), max(73.0, max(allv) + 3.5)
    ax1.set_ylim(ymin4, ymax4)
    ax1.set_yticks(np.arange(np.ceil(ymin4 / 5.0) * 5.0, ymax4 + 0.01, 5.0))
    ax1.set_xlabel("Verifier detectability $\\delta$")
    ax1.set_ylabel("Infected agents (%)")
    _clean(ax1, "y")
    ax1.set_title("(a)  Detectability sweep")

    # annotations (data-driven)
    d0, d1 = str(deltas[0]), str(deltas[-1])
    vals0 = [_v(hid["by_detect"][d0], s) for s in ("uniform", "risk", "betweenness", "greedy", "oracle")]
    span0 = max(vals0) - min(vals0)
    ax1.annotate(f"$\\delta$ = {deltas[0]:g}: all placements within {span0:.1f} pp",
                 xy=(deltas[0] + 0.015, max(vals0) + 0.6), xytext=(deltas[0] + 0.055, 66.0),
                 fontsize=6.8, color="#333333", va="center",
                 arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=2))
    g1, u1 = _v(hid["by_detect"][d1], "greedy"), _v(hid["by_detect"][d1], "uniform")
    ax1.annotate(f"$\\delta$ = {deltas[-1]:g}: greedy {g1:.1f}% vs. uniform {u1:.1f}%",
                 xy=(deltas[-1] - 0.005, g1 - 0.6), xytext=(deltas[-1] - 0.36, 35.6),
                 fontsize=6.8, color="#333333", va="center",
                 arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=2))

    cmp_set = ("risk", "betweenness", "greedy")
    offs = {"risk": 0.24, "betweenness": 0.0, "greedy": -0.24}
    lo_min, hi_max = 0.0, 0.0
    for s in cmp_set:
        for i, d in enumerate(deltas):
            dd, lo, hi = _paired(hid["by_detect"][str(d)], "uniform", s)
            lo_min, hi_max = min(lo_min, lo), max(hi_max, hi)
            y = i + offs[s]
            sig = lo > 0 or hi < 0
            _dot_whisker(ax2, dd, y, lo, hi, C[s], filled=sig)
            ax2.text(max(hi, 0.0) + 0.5, y, f"{dd:+.1f}" + ("" if sig else " n.s."), va="center",
                     ha="left", fontsize=6.5, color="#1A1A1A" if sig else "#7A7A7A")
    ax2.axvline(0.0, color="#3A3A3A", lw=0.8, zorder=1)
    ax2.set_yticks(range(len(deltas)))
    ax2.set_yticklabels([f"$\\delta$ = {d:g}" for d in deltas])
    ax2.set_ylim(len(deltas) - 0.45, -0.75)
    xmin2, xmax2 = min(-5.4, lo_min - 1.5), max(22.5, hi_max + 5.5)
    ax2.set_xlim(xmin2, xmax2)
    ax2.set_xticks(np.arange(np.ceil(xmin2 / 4.0) * 4.0, xmax2 + 0.01, 4.0))
    ax2.set_xlabel("Uniform − strategy (pp; > 0: strategy is better)")
    _clean(ax2, "x")
    ax2.legend([Line2D([0], [0], marker="o", ls="", color=C[s], ms=4.2) for s in cmp_set],
               [SHORT[s] for s in cmp_set], loc="upper center", bbox_to_anchor=(0.5, 1.005),
               ncol=3, fontsize=6.8, handlelength=0.9, columnspacing=1.0, handletextpad=0.35,
               borderaxespad=0.0)
    ax2.set_title("(b)  Advantage over uniform (95% CI)")

    handles, labels = ax1.get_legend_handles_labels()
    order = [labels.index(SHORT[s]) for s in series]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
               ncol=6, fontsize=7.0, handlelength=1.5, columnspacing=1.1, borderaxespad=0.0)
    return _save(fig, out_dir, "04_hidden_vs_visible.png")


# --------------------------------------------------------------------------- fig 5
def plot_noise(result: dict, out_dir: str) -> str:
    noise = result["noise"]
    sigmas = [float(x) for x in noise["values"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.get_layout_engine().set(w_pad=0.035, wspace=0.05)

    series = ("traffic", "risk", "betweenness", "greedy", "oracle", "uniform")
    for s in series:
        ys = [_v(noise["by_sigma"][str(v)], s) for v in sigmas]
        _line(ax1, sigmas, ys, s, lw=1.55 if s in OURS else 1.25, z=4 if s in OURS else 3)
    base = _v(noise["by_sigma"][str(sigmas[0])], "none")
    allv = [_v(noise["by_sigma"][str(v)], s) for v in sigmas for s in series]
    ymin5, ymax5 = min(39.0, min(allv) - 1.2), max(55.2, max(allv) + 1.6)
    ax1.set_xlim(-0.012, 0.525)
    ax1.set_ylim(ymin5, ymax5)
    ax1.set_xticks(sigmas)
    ax1.set_xticklabels([f"{v:g}" for v in sigmas])
    ax1.set_yticks(np.arange(np.ceil(ymin5 / 2.0) * 2.0, ymax5 + 0.01, 2.0))
    ax1.set_xlabel("Log-feature noise $\\sigma$")
    ax1.set_ylabel("Infected agents (%)")
    _clean(ax1, "y")
    ax1.text(0.0, ymax5 - 0.65, f"No defense: {base:.1f}% (off scale)", fontsize=6.6, color=C["none"], va="center")
    ax1.set_title("(a)  Infected fraction vs. log noise")

    rho = [noise["by_sigma"][str(v)]["_estimator"]["spearman"] for v in sigmas]
    topk = [noise["by_sigma"][str(v)]["_estimator"]["topk_overlap_oracle"] for v in sigmas]
    ax2.plot(sigmas, rho, color="#1A1A1A", marker="o", ms=4.2, lw=1.6, label="Spearman $\\rho$ (risk vs. true $p$)", zorder=3)
    ax2.plot(sigmas, topk, color="#8C8C8C", marker="s", ms=3.8, lw=1.3, ls=(0, (4, 2)),
             label="Top-$k$ overlap with oracle", zorder=3)
    for xs, ys in ((sigmas, rho), (sigmas, topk)):
        for xi, yi in zip(xs, ys):
            ax2.text(xi, yi + (0.045 if ys is rho else -0.06), f"{yi:.2f}", ha="center",
                     va="bottom" if ys is rho else "top", fontsize=6.0, color="#333333")
    ax2.set_xlim(-0.04, 0.525)
    ax2.set_ylim(0.08, 1.14)
    ax2.set_xticks(sigmas)
    ax2.set_xticklabels([f"{v:g}" for v in sigmas])
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("Log-feature noise $\\sigma$")
    ax2.set_ylabel("Rank correlation / overlap")
    _clean(ax2, "y")
    ax2.legend(loc="upper right", fontsize=6.7, handlelength=1.8, borderaxespad=0.15)
    ax2.set_title("(b)  Risk-score quality vs. log noise")

    handles, labels = ax1.get_legend_handles_labels()
    order = [labels.index(SHORT[s]) for s in series]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
               ncol=6, fontsize=7.0, handlelength=1.5, columnspacing=1.0, borderaxespad=0.0)
    return _save(fig, out_dir, "05_noise.png")


# --------------------------------------------------------------------------- fig 6
def plot_budget(result: dict, out_dir: str) -> str:
    bud = result["budget"]
    pcts = [100.0 * float(x) for x in bud["values"]]
    default = 100.0 * result["config"]["budget_frac"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.28, 1.0]})
    fig.get_layout_engine().set(w_pad=0.035, wspace=0.05)

    for s in LINE_SET:
        ys = [_v(bud["by_frac"][str(f)], s) for f in bud["values"]]
        _line(ax1, pcts, ys, s, lw=1.55 if s in OURS else 1.25, z=4 if s in OURS else 3)
    ax1.axvline(default, color="#8C8C8C", lw=0.9, ls=(0, (2, 2)), zorder=0)
    allv = [_v(bud["by_frac"][str(f)], s) for f in bud["values"] for s in LINE_SET]
    ymin6, ymax6 = min(16.0, min(allv) - 4.0), max(70.0, max(allv) + 4.0)
    ax1.text(default + 0.9, ymax6 - 1.2, "default budget", fontsize=6.3, color="#666666", va="top", ha="left")
    ax1.set_xlim(-1.2, 47.5)
    ax1.set_ylim(ymin6, ymax6)
    ax1.set_xticks([0, 5, 10, 15, 20, 30, 45])
    ax1.set_yticks(np.arange(np.ceil(ymin6 / 10.0) * 10.0, ymax6 + 0.01, 10.0))
    ax1.set_xlabel("Verifier budget (% of edges)")
    ax1.set_ylabel("Infected agents (%)")
    _clean(ax1, "y")
    ax1.legend(loc="lower left", fontsize=6.6, ncol=2, handlelength=1.5, columnspacing=0.9,
               labelspacing=0.25, borderaxespad=0.15)
    ax1.set_title("(a)  Infected fraction vs. budget")

    cost = ("risk", "greedy", "traffic", "uniform")
    for s in cost:
        ys = [_v(bud["by_frac"][str(f)], s, "latency_overhead") for f in bud["values"]]
        _line(ax2, pcts, ys, s, lw=1.55 if s in OURS else 1.25, z=4 if s in OURS else 3)
    ax2.axvline(default, color="#8C8C8C", lw=0.9, ls=(0, (2, 2)), zorder=0)
    latv = [_v(bud["by_frac"][str(f)], s, "latency_overhead") for f in bud["values"] for s in cost]
    ymax6b = max(33.5, max(latv) + 3.0)
    ax2.text(default + 0.9, ymax6b - 0.6, "default budget", fontsize=6.3, color="#666666", va="top", ha="left")
    ax2.set_xlim(-1.2, 47.5)
    ax2.set_ylim(-1.0, ymax6b)
    ax2.set_xticks([0, 5, 10, 15, 20, 30, 45])
    ax2.set_yticks(np.arange(0, ymax6b + 0.01, 5.0))
    ax2.set_xlabel("Verifier budget (% of edges)")
    ax2.set_ylabel("Latency overhead (%)")
    _clean(ax2, "y")
    ax2.legend(loc="upper left", fontsize=6.7, handlelength=1.5, borderaxespad=0.15)
    ax2.set_title("(b)  Verification cost on normal tasks")
    return _save(fig, out_dir, "06_budget.png")


# --------------------------------------------------------------------------- fig 7
def plot_dynamics(result: dict, out_dir: str) -> str:
    dyn = result["dynamics"]
    curves = dyn["curves"]
    rounds = max(len(v) for v in curves.values())
    xs = np.arange(rounds)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.get_layout_engine().set(w_pad=0.035, wspace=0.05)

    series = ("none", "uniform", "risk", "betweenness", "greedy")
    for s in series:
        ys = [100.0 * v for v in curves[s]]
        _line(ax1, np.arange(len(ys)), ys, s, lw=1.55 if s in OURS else 1.25, ms=3.2, z=4 if s in OURS else 3)
    ymax7 = max(74.0, max(100.0 * v for s in series for v in curves[s]) + 4.0)
    ax1.set_xlim(-0.4, rounds - 0.6)
    ax1.set_ylim(0, ymax7)
    ax1.set_xticks(xs[::2])
    ax1.set_yticks(np.arange(0, ymax7 + 0.01, 10.0))
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Infected agents (%)")
    _clean(ax1, "y")
    ax1.legend(loc="upper left", fontsize=6.7, handlelength=1.5, borderaxespad=0.15)
    ax1.set_title("(a)  Cumulative infections")

    for s in ("none", "uniform", "risk", "greedy"):
        ys = np.array([100.0 * v for v in curves[s]])
        new = np.diff(ys, prepend=0.0)
        _line(ax2, np.arange(len(new)), new, s, lw=1.55 if s in OURS else 1.25, ms=3.2, z=4 if s in OURS else 3)
    ax2.set_xlim(-0.4, rounds - 0.6)
    ax2.set_ylim(0, None)
    ax2.set_xticks(xs[::2])
    ax2.set_xlabel("Round")
    ax2.set_ylabel("New infections (% of agents)")
    _clean(ax2, "y")
    ax2.legend(loc="upper right", fontsize=6.7, handlelength=1.5, borderaxespad=0.15)
    ax2.set_title("(b)  New infections per round")
    return _save(fig, out_dir, "07_dynamics.png")


# --------------------------------------------------------------------------- all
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
