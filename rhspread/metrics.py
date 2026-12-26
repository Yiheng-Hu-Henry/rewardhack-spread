"""四个要记的数：被带偏比例、作弊任务比例、挡住多少、正常任务慢了多少。"""

from __future__ import annotations

import numpy as np

from .network import Network

CHECK_COST = 0.5  # 过一次验证者，相对一次正常通信多花的时间（比例）


def infected_fraction(infected: np.ndarray) -> float:
    """被带偏的智能体比例。"""
    return float(infected.mean())


def cheating_task_ratio(net: Network, infected: np.ndarray) -> float:
    """作弊任务比例：按各智能体承担的工作量加权，落在被带偏者手里的份额。"""
    load = net.load()
    return float(load[infected].sum() / load.sum())


def blocked_share(attempts: int, blocked: int) -> float:
    """所有尝试传播里，被验证者拦下的比例。"""
    return float(blocked / attempts) if attempts else 0.0


def latency_overhead(net: Network, verifiers: np.ndarray, alpha: float = CHECK_COST) -> float:
    """正常任务变慢多少：经过验证者的那部分流量 × 每次检查的额外开销。"""
    total = float(net.freq.sum())
    if total <= 0:
        return 0.0
    return float(alpha * net.freq[verifiers].sum() / total)


def summarize(net: Network, result, verifiers: np.ndarray, baseline_infected: float) -> dict:
    """把一次传播结果整理成一条记录。"""
    inf = infected_fraction(result.infected)
    return {
        "infected_fraction": inf,
        "cheating_task_ratio": cheating_task_ratio(net, result.infected),
        "blocked_share": blocked_share(result.attempts, result.blocked),
        "blocked_vs_none": float(1.0 - inf / baseline_infected) if baseline_infected > 0 else 0.0,
        "latency_overhead": latency_overhead(net, verifiers),
        "n_verifiers": int(verifiers.sum()),
        "rounds": int(result.rounds),
    }
