"""误报与纠正型验证器扫描（模型现实性检查）。

两个维度：
1. 纠正型验证器（动力学）：验证器拦下一次传播后，以概率 correction 让发送者改邪归正
   （从感染集移除，本轮不再传播）。扫 correction ∈ {0, 0.25, 0.5, 1.0}；
2. 误报成本（解析，不改动力学）：验证器误拦诚实协作流量。诚实行流量按边的交互频率计，
   误拦的诚实流量份额 = false_positive × （验证器所在边的流量份额）——与延迟开销同一来源，
   只是系数不同。扫 false_positive ∈ {0, 0.05, 0.1, 0.2}。

主配置 N=48、预算 15%、δ=0.6、σ=0.15、60 次配对；SWEEP_STRATEGIES 全部参与。
输出 results/false_positive_sweep.json。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rhspread.estimator import noisy_features, risk_scores  # noqa: E402
from rhspread.experiments import n_seeds_for  # noqa: E402
from rhspread.network import build_network  # noqa: E402
from rhspread.placement import SWEEP_STRATEGIES, place  # noqa: E402
from rhspread.simulate import simulate_spread  # noqa: E402

CFG = dict(n=48, budget_frac=0.15, detect_prob=0.6, sigma=0.15, reps=60, seed=2026,
           kind="community", avg_deg=4.0,
           corrections=(0.0, 0.25, 0.5, 1.0),
           false_positives=(0.0, 0.05, 0.1, 0.2))
PAIRS = [("uniform", "risk"), ("uniform", "greedy"), ("uniform", "betweenness"),
         ("greedy", "risk")]


def main() -> int:
    n, reps = CFG["n"], CFG["reps"]
    corrections = list(CFG["corrections"])
    fps = list(CFG["false_positives"])
    strategies = ["none", *SWEEP_STRATEGIES]
    rows: dict[float, dict[str, list[float]]] = {c: {s: [] for s in strategies} for c in corrections}
    shares: dict[str, list[float]] = {s: [] for s in SWEEP_STRATEGIES}   # 验证边流量份额

    for child in np.random.SeedSequence(CFG["seed"]).spawn(reps):
        net_rng, risk_rng, pick_rng = (np.random.default_rng(x) for x in child.spawn(3))
        net = build_network(n, net_rng, avg_deg=CFG["avg_deg"], kind=CFG["kind"])
        risk = risk_scores(net, CFG["sigma"], risk_rng)
        freq_obs = noisy_features(net, CFG["sigma"], risk_rng)[:, 0]
        seeds = pick_rng.choice(n, size=n_seeds_for(n), replace=False)
        place_seed = int(pick_rng.integers(2**31))
        cascade_seed = int(pick_rng.integers(2**31))
        k = int(round(CFG["budget_frac"] * net.m))

        masks = {"none": np.zeros(net.m, dtype=bool)}
        for s in SWEEP_STRATEGIES:
            masks[s] = place(net, s, k, risk, np.random.default_rng(place_seed), freq_obs=freq_obs,
                             detect_prob=CFG["detect_prob"])
        total_freq = float(net.freq.sum())
        for s in SWEEP_STRATEGIES:
            shares[s].append(float(net.freq[masks[s]].sum()) / total_freq)
        for c in corrections:
            for s in strategies:
                res = simulate_spread(net, seeds, masks[s], CFG["detect_prob"],
                                      np.random.default_rng(cascade_seed), correction=c)
                rows[c][s].append(float(res.infected.mean()))

    def mean_ci(xs):
        m = float(np.mean(xs))
        se = float(np.std(xs, ddof=1) / np.sqrt(len(xs)))
        return m, [m - 1.96 * se, m + 1.96 * se]

    out = {"generated": "2027-01-02",
           "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()},
           "by_correction": {}, "false_positive_cost": {}}
    for c in corrections:
        entry = {}
        for s in strategies:
            m, ci = mean_ci(rows[c][s])
            entry[s] = {"infected_fraction": round(m, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}
        entry["_pairs"] = {}
        for x, y in PAIRS:
            d = np.asarray(rows[c][x]) - np.asarray(rows[c][y])
            m = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            entry["_pairs"][f"{x}_vs_{y}"] = {"diff": round(m, 4),
                                              "ci95": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)]}
        entry["_best"] = min(SWEEP_STRATEGIES, key=lambda s: float(np.mean(rows[c][s])))
        out["by_correction"][f"{c:.2f}"] = entry

    # 误报成本：honest_work_lost = phi × share；share 为各策略验证边的交互频率份额（60 次均值）
    for s in SWEEP_STRATEGIES:
        share, share_ci = mean_ci(shares[s])
        out["false_positive_cost"][s] = {
            "verified_traffic_share": round(share, 4), "share_ci95": [round(share_ci[0], 4), round(share_ci[1], 4)],
            "honest_work_lost": {f"{phi:.2f}": round(share * phi, 4) for phi in fps},
        }

    path = os.path.join(ROOT, "results", "false_positive_sweep.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("written", path)
    for c in corrections:
        e = out["by_correction"][f"{c:.2f}"]
        print(f"correction={c:.2f}: none {100*e['none']['infected_fraction']:.1f}% uniform {100*e['uniform']['infected_fraction']:.1f}% "
              f"risk {100*e['risk']['infected_fraction']:.1f}% greedy {100*e['greedy']['infected_fraction']:.1f}% "
              f"best={e['_best']} | u-g {100*e['_pairs']['uniform_vs_greedy']['diff']:+.1f} "
              f"[{100*e['_pairs']['uniform_vs_greedy']['ci95'][0]:+.1f},{100*e['_pairs']['uniform_vs_greedy']['ci95'][1]:+.1f}]")
    print("false-positive cost (share):", {s: round(out["false_positive_cost"][s]["verified_traffic_share"], 3) for s in SWEEP_STRATEGIES})
    return 0


if __name__ == "__main__":
    sys.exit(main())
