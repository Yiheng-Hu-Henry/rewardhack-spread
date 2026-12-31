"""对抗规避（evasion）扫描：被带偏者知道哪些边有验证者后，在这些边上少走该通道。

模型（见 rhspread/simulate.py 的 evasion 参数）：有验证者的边上传播概率乘 (1 − evasion)，
检测仍按 δ。扫 evasion ∈ {0, 0.5, 1.0}，主配置 N=48、预算 15%、δ=0.6、σ=0.15、60 次配对；
同一批网络 / 种子 / 随机数下比较 10 种放法（SWEEP_STRATEGIES）。输出 results/evasion_sweep.json。

用法：python scripts/evasion_sweep.py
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
           kind="community", avg_deg=4.0, alphas=(0.0, 0.5, 1.0))
PAIRS = [("uniform", "risk"), ("uniform", "greedy"), ("uniform", "betweenness"),
         ("uniform", "traffic"), ("greedy", "risk")]


def main() -> int:
    n, reps = CFG["n"], CFG["reps"]
    alphas = list(CFG["alphas"])
    strategies = ["none", *SWEEP_STRATEGIES]
    rows: dict[float, dict[str, list[float]]] = {a: {s: [] for s in strategies} for a in alphas}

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
        for a in alphas:
            for s in strategies:
                res = simulate_spread(net, seeds, masks[s], CFG["detect_prob"],
                                      np.random.default_rng(cascade_seed), evasion=a)
                rows[a][s].append(float(res.infected.mean()))

    def mean_ci(xs):
        m = float(np.mean(xs))
        se = float(np.std(xs, ddof=1) / np.sqrt(len(xs)))
        return m, [m - 1.96 * se, m + 1.96 * se]

    out = {"generated": "2026-12-31", "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()},
           "by_alpha": {}}
    for a in alphas:
        entry = {}
        for s in strategies:
            m, ci = mean_ci(rows[a][s])
            entry[s] = {"infected_fraction": round(m, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}
        entry["_pairs"] = {}
        for x, y in PAIRS:
            d = np.asarray(rows[a][x]) - np.asarray(rows[a][y])
            m = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            entry["_pairs"][f"{x}_vs_{y}"] = {"diff": round(m, 4),
                                              "ci95": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)]}
        entry["_best"] = min(SWEEP_STRATEGIES, key=lambda s: rows[a][s] and float(np.mean(rows[a][s])))
        out["by_alpha"][f"{a:.1f}"] = entry

    path = os.path.join(ROOT, "results", "evasion_sweep.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("written", path)
    for a in alphas:
        e = out["by_alpha"][f"{a:.1f}"]
        print(f"alpha={a:.1f}: none {100 * e['none']['infected_fraction']:.1f}% uniform {100 * e['uniform']['infected_fraction']:.1f}% "
              f"risk {100 * e['risk']['infected_fraction']:.1f}% greedy {100 * e['greedy']['infected_fraction']:.1f}% "
              f"best={e['_best']} | u-r {100 * e['_pairs']['uniform_vs_risk']['diff']:+.1f} "
              f"[{100 * e['_pairs']['uniform_vs_risk']['ci95'][0]:+.1f},{100 * e['_pairs']['uniform_vs_risk']['ci95'][1]:+.1f}] "
              f"u-g {100 * e['_pairs']['uniform_vs_greedy']['diff']:+.1f} "
              f"[{100 * e['_pairs']['uniform_vs_greedy']['ci95'][0]:+.1f},{100 * e['_pairs']['uniform_vs_greedy']['ci95'][1]:+.1f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
