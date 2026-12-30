"""一键跑完实验：出报告、出图、打印摘要。

用法（在仓库根目录）：
    python run_experiments.py
    python run_experiments.py --n 48 --reps 100 --seed 2026 --out results
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from rhspread.experiments import run_all
from rhspread.network import KIND_NAMES_CN
from rhspread.placement import STRATEGY_NAMES_CN
from rhspread.plots import make_all_figures
from rhspread.report import write_report

ROOT = os.path.dirname(os.path.abspath(__file__))
STRATS = ("none", "uniform", "random", "degree", "pagerank", "bridge", "traffic", "risk", "betweenness", "mincut", "greedy", "celf", "oracle")
NAMES = {"none": "不布防", **STRATEGY_NAMES_CN}
KEY = ("none", "uniform", "traffic", "risk", "betweenness", "greedy", "oracle")


def _print_summary(result: dict, report_path: str, out_dir: str) -> None:
    cfg = result["config"]
    head = result["headline"]
    print(f"\n=== 0. 主配置对照（N={cfg['n']}，预算 {cfg['budget_frac'] * 100:.0f}%，δ={cfg['detect_prob']}，σ={cfg['sigma']}，{cfg['reps']} 次配对）===")
    print(f"{'放法':<12}{'被带偏':>8}{'作弊任务':>9}{'拦下':>7}{'比不布防少':>11}{'变慢':>7}{'轮次':>6}")
    for s in STRATS:
        v = head[s]
        lo, hi = v["_ci"]["infected_fraction"]
        print(
            f"{NAMES[s]:<12}{v['infected_fraction'] * 100:>7.1f}%{v['cheating_task_ratio'] * 100:>8.1f}%"
            f"{v['blocked_share'] * 100:>6.1f}%{v['blocked_vs_none'] * 100:>10.1f}%{v['latency_overhead'] * 100:>6.1f}%"
            f"{v['rounds']:>6.2f}   95%CI[{lo * 100:.1f}, {hi * 100:.1f}]"
        )
    for a, b in (("uniform", "greedy"), ("greedy", "celf"), ("greedy", "risk"), ("betweenness", "risk"), ("oracle", "risk"), ("uniform", "mincut"), ("uniform", "risk")):
        p = head["_paired"][f"{a}_vs_{b}"]["infected_fraction"]
        print(
            f"  配对 {NAMES[a]} − {NAMES[b]} = {p['diff'] * 100:+.1f} pp，95%CI[{p['ci95'][0] * 100:+.1f}, {p['ci95'][1] * 100:+.1f}]，"
            f"{NAMES[a]}更优占比 {p['win_rate'] * 100:.0f}%"
        )
    est = head["_estimator"]
    print(
        f"  风险分质量：Spearman {est['spearman']:.3f}，Top-k 重合 oracle {est['topk_overlap_oracle'] * 100:.0f}% / "
        f"只看频率 {est['topk_overlap_traffic'] * 100:.0f}%"
    )

    sweep = result["size_sweep"]
    print("\n=== 1. 规模扫描（被带偏比例 %）===")
    print(f"{'N':>4}" + "".join(f"{NAMES[s]:>10}" for s in KEY))
    for n in sweep["values"]:
        v = sweep["by_n"][str(n)]
        print(f"{n:>4}" + "".join(f"{v[s]['infected_fraction'] * 100:>9.1f}%" for s in KEY))

    hid = result["hidden"]
    print("\n=== 2. 检测概率 δ（被带偏比例 %）===")
    for d in hid["values"]:
        v = hid["by_detect"][str(d)]
        print(
            f"  δ={d:<4}"
            + "".join(f"{NAMES[s]} {v[s]['infected_fraction'] * 100:.1f}%  " for s in ("none", "uniform", "risk", "betweenness", "greedy"))
        )

    noise = result["noise"]
    print("\n=== 3. 估计噪声 σ（被带偏比例 %）===")
    for s in noise["values"]:
        v = noise["by_sigma"][str(s)]
        print(
            f"  σ={s:<4}"
            + "".join(f"{NAMES[k]} {v[k]['infected_fraction'] * 100:.1f}%  " for k in ("risk", "betweenness", "greedy", "uniform", "oracle"))
        )

    bud = result["budget"]
    print("\n=== 4. 预算曲线（被带偏比例 %）===")
    for f in bud["values"]:
        v = bud["by_frac"][str(f)]
        print(
            f"  预算 {float(f) * 100:>4.0f}%  "
            + "".join(f"{NAMES[k]} {v[k]['infected_fraction'] * 100:.1f}%  " for k in ("none", "uniform", "risk", "betweenness", "greedy", "oracle"))
        )

    nk = result["network_kind"]
    print("\n=== 5. 网络结构（被带偏比例 %）===")
    for kd in nk["kinds"]:
        v = nk["by_kind"][kd]
        pp = v["_paired"]["uniform_vs_greedy"]["infected_fraction"]
        print(
            f"  {KIND_NAMES_CN.get(kd, kd):<5}"
            + "".join(f"{NAMES[s]} {v[s]['infected_fraction'] * 100:.1f}%  " for s in ("none", "uniform", "risk", "betweenness", "greedy", "oracle"))
            + f"| 均匀放 − 贪心 {-pp['diff'] * 100:+.1f} pp"
        )

    dyn = result["dynamics"]
    print("\n=== 6. 传播过程（每轮被带偏 %）===")
    for s in ("none", "greedy", "risk", "uniform"):
        curve = " → ".join(f"{x * 100:.0f}" for x in dyn["curves"][s][:10])
        print(f"  {NAMES[s]:<8} {curve}")

    if "seed_sweep" in result:
        ss = result["seed_sweep"]
        print("\n=== 7. 多种子稳健性（配对差，pp）===")
        for sd in ss["values"]:
            v = ss["by_seed"][str(sd)]
            pg = v["_paired"]["uniform_vs_greedy"]["infected_fraction"]
            pr = v["_paired"]["uniform_vs_risk"]["infected_fraction"]
            print(
                f"  seed {sd}  均匀−贪心 {100 * pg['diff']:+.1f} [{100 * pg['ci95'][0]:+.1f},{100 * pg['ci95'][1]:+.1f}]"
                f"  均匀−风险 {100 * pr['diff']:+.1f} [{100 * pr['ci95'][0]:+.1f},{100 * pr['ci95'][1]:+.1f}]"
            )

    if "granularity" in result:
        g = result["granularity"]
        print("\n=== 8. 边级 vs 节点级（被带偏 %，同被检查边数预算）===")
        for s in ("uniform", "risk", "greedy", "oracle", "node_uniform", "node_risk", "node_greedy", "node_oracle"):
            print(f"  {NAMES[s]:<14} {100 * g[s]['infected_fraction']:5.1f}%  检查边数 {g[s]['n_verifiers']:.1f}")

    try:
        shown = os.path.relpath(report_path, ROOT)
        shown_dir = os.path.relpath(out_dir, ROOT)
    except ValueError:  # --out 指向了另一个盘符
        shown = report_path
        shown_dir = out_dir
    print(f"\n报告已写入：{shown}")
    print(f"图表在：{os.path.join(shown_dir, 'figures')}/ ，完整数字在：{os.path.join(shown_dir, 'metrics.json')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="rhspread：跑完传播与布防实验并生成报告")
    parser.add_argument("--n", type=int, default=48, help="主配置的智能体数量（默认 48）")
    parser.add_argument("--reps", type=int, default=120, help="每种配置的配对重复次数（默认 120）")
    parser.add_argument("--seed", type=int, default=2026, help="主种子（默认 2026）")
    parser.add_argument("--out", type=str, default=os.path.join(ROOT, "results"), help="输出目录（默认 results/）")
    args = parser.parse_args(argv)

    result = run_all(n=args.n, reps=args.reps, seed=args.seed)
    os.makedirs(args.out, exist_ok=True)
    figures = make_all_figures(result, args.out)
    report_path = write_report(result, args.out, figures)

    compact = {k: v for k, v in result.items()}
    compact["figures"] = [os.path.relpath(p, args.out) for p in figures.values()]
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, indent=2)

    _print_summary(result, report_path, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
