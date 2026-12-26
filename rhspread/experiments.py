"""四组实验 + 一组传播过程记录。

1. 网络规模扫描：8 → 256 个智能体，同样预算下按风险放 vs 均匀放 vs 随机放
2. 漏洞类型：隐藏型（难检测）vs 明显型（好检测）
3. 估计噪声：历史日志的特征越糊，按风险放还能不能赢
4. 预算曲线：验证者从 0 加到 45% 的边
5. 传播过程：每一轮被带偏的比例怎么长起来
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .estimator import noisy_features, risk_scores
from .metrics import infected_fraction, summarize
from .network import build_network
from .placement import STRATEGIES, place
from .simulate import simulate_spread

DEFAULT_CONFIG = {
    "n": 48,
    "avg_deg": 4.0,
    "budget_frac": 0.15,
    "detect_prob": 0.6,
    "sigma": 0.15,
    "reps": 120,
    "seed": 2026,
}

SIZE_VALUES = (8, 12, 24, 48, 96, 192, 256)
HIDDEN_VALUES = (0.2, 0.5, 0.85)
NOISE_VALUES = (0.0, 0.1, 0.2, 0.3, 0.5)
BUDGET_VALUES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45)

_KEYS = ("infected_fraction", "cheating_task_ratio", "blocked_share", "blocked_vs_none", "latency_overhead", "n_verifiers")


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in _KEYS}


def n_seeds_for(n: int) -> int:
    """初始作弊者数量随规模放大：每约 32 个智能体 1 个。"""
    return max(1, int(round(n / 32)))


def run_setting(
    n: int,
    budget_frac: float,
    detect_prob: float,
    sigma: float,
    reps: int,
    seed: int,
    strategies: tuple[str, ...] = STRATEGIES,
    avg_deg: float = 4.0,
    keep_curves: bool = False,
) -> dict:
    """在一种配置下做 reps 次配对实验（同一张网、同一批种子智能体、同一串随机数）。"""
    rows: dict[str, list[dict]] = defaultdict(list)
    curves: dict[str, list[np.ndarray]] = defaultdict(list)
    baseline: list[float] = []

    ss = np.random.SeedSequence(seed)
    for child in ss.spawn(reps):
        net_rng, risk_rng, pick_rng = (np.random.default_rng(s) for s in child.spawn(3))
        net = build_network(n, net_rng, avg_deg=avg_deg)
        risk = risk_scores(net, sigma, risk_rng)
        freq_obs = noisy_features(net, sigma, risk_rng)[:, 0]  # 日志里观测到的交互频率（同样带噪声）
        seeds = pick_rng.choice(n, size=n_seeds_for(n), replace=False)
        place_seed = int(pick_rng.integers(2**31))
        cascade_seed = int(pick_rng.integers(2**31))
        k = int(round(budget_frac * net.m))

        none_mask = np.zeros(net.m, dtype=bool)
        base = simulate_spread(net, seeds, none_mask, detect_prob, np.random.default_rng(cascade_seed))
        base_inf = infected_fraction(base.infected)
        baseline.append(base_inf)
        rows["none"].append(summarize(net, base, none_mask, base_inf))
        if keep_curves:
            curves["none"].append(base.curve)

        for s in strategies:
            verifiers = place(net, s, k, risk, np.random.default_rng(place_seed), freq_obs=freq_obs)
            res = simulate_spread(net, seeds, verifiers, detect_prob, np.random.default_rng(cascade_seed))
            rows[s].append(summarize(net, res, verifiers, base_inf))
            if keep_curves:
                curves[s].append(res.curve)

    out = {s: _mean(rows[s]) for s in ["none", *strategies]}
    out["_reps"] = reps
    out["_baseline_infected"] = float(np.mean(baseline))
    if keep_curves:
        out["_curves"] = {s: [c.tolist() for c in cs] for s, cs in curves.items()}
    return out


def _mean_curve(curves: list[list[float]], max_rounds: int = 12) -> list[float]:
    """把多次传播的逐轮曲线对齐：提前结束的那次按最后一轮的值延到最长（已停在终态）。"""
    length = min(max_rounds, max(len(c) for c in curves))
    acc = np.zeros(length)
    for c in curves:
        padded = list(c[:length]) + [c[-1]] * max(0, length - len(c))
        acc += np.asarray(padded[:length])
    return [float(x) for x in acc / len(curves)]


def run_all(
    n: int = 48,
    reps: int = 120,
    seed: int = 2026,
    avg_deg: float = 4.0,
    budget_frac: float = 0.15,
    detect_prob: float = 0.6,
    sigma: float = 0.15,
) -> dict:
    """跑完所有实验，返回可直接写 JSON / 画图的汇总。"""
    config = {
        "n": n,
        "avg_deg": avg_deg,
        "budget_frac": budget_frac,
        "detect_prob": detect_prob,
        "sigma": sigma,
        "reps": reps,
        "seed": seed,
    }
    result: dict = {"config": config}

    # 1. 网络规模扫描
    size_by_n = {}
    for i, size in enumerate(SIZE_VALUES):
        r = run_setting(
            n=size,
            budget_frac=budget_frac,
            detect_prob=detect_prob,
            sigma=sigma,
            reps=reps,
            seed=seed + 101 * (i + 1),
            avg_deg=avg_deg,
        )
        size_by_n[str(size)] = r
    result["size_sweep"] = {"values": list(SIZE_VALUES), "by_n": size_by_n}

    # 2. 隐藏型 vs 明显型漏洞
    hidden_by_delta = {}
    for delta in HIDDEN_VALUES:
        hidden_by_delta[str(delta)] = run_setting(
            n=n,
            budget_frac=budget_frac,
            detect_prob=delta,
            sigma=sigma,
            reps=reps,
            seed=seed + 7001,  # 同一批网络、同一批种子智能体，只换检测概率
            avg_deg=avg_deg,
        )
    result["hidden"] = {"values": list(HIDDEN_VALUES), "by_detect": hidden_by_delta}

    # 3. 估计噪声
    noise_by_sigma = {}
    for s in NOISE_VALUES:
        noise_by_sigma[str(s)] = run_setting(
            n=n,
            budget_frac=budget_frac,
            detect_prob=detect_prob,
            sigma=s,
            reps=reps,
            seed=seed + 13001,  # 同一批网络，只换历史日志的噪声
            avg_deg=avg_deg,
        )
    result["noise"] = {"values": list(NOISE_VALUES), "by_sigma": noise_by_sigma}

    # 4. 预算曲线
    budget_by_frac = {}
    for f in BUDGET_VALUES:
        budget_by_frac[str(f)] = run_setting(
            n=n,
            budget_frac=f,
            detect_prob=detect_prob,
            sigma=sigma,
            reps=reps,
            seed=seed + 19001,  # 同一批网络，只换预算
            avg_deg=avg_deg,
        )
    result["budget"] = {"values": list(BUDGET_VALUES), "by_frac": budget_by_frac}

    # 5. 主配置下的完整对照（5 种策略）
    result["headline"] = run_setting(
        n=n,
        budget_frac=budget_frac,
        detect_prob=detect_prob,
        sigma=sigma,
        reps=reps,
        seed=seed + 25001,
        avg_deg=avg_deg,
    )

    # 6. 传播过程：每一轮被带偏的比例
    dyn = run_setting(
        n=n,
        budget_frac=budget_frac,
        detect_prob=detect_prob,
        sigma=sigma,
        reps=reps,
        seed=seed + 25001,
        avg_deg=avg_deg,
        strategies=("risk", "uniform", "random"),
        keep_curves=True,
    )
    curves = dyn.pop("_curves")
    result["dynamics"] = {
        "rounds": max(len(_mean_curve(cs)) for cs in curves.values()),
        "curves": {s: _mean_curve(cs) for s, cs in curves.items()},
        "final": {s: float(np.mean([c[-1] for c in cs])) for s, cs in curves.items()},
    }
    return result
