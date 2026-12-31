"""独立级联传播模拟：一个智能体先作弊，沿通信网络一层层传开。

规则（每一轮）：
- 刚被带偏的智能体，沿出边向还没被带偏的邻居发送自己的做法；
- 这条边没有验证者：以 p_e 的概率把邻居带偏；
- 这条边有验证者：以 δ（检测概率）拦下；没拦下则照常以 p_e 传播；
- 对抗规避（evasion，可选）：被带偏者知道哪些边有验证者，在这些边上少用该通道——
  传播概率降为 p_e × (1 − evasion)，被拦下后仍按 δ 判定。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .network import Network


@dataclass
class SpreadResult:
    infected: np.ndarray  # (n,) bool
    curve: np.ndarray  # 每轮结束后的被带偏比例（含第 0 轮）
    attempts: int  # 尝试传播的次数
    blocked: int  # 被验证者拦下的次数
    rounds: int


def simulate_spread(
    net: Network,
    seed_agents: int | Sequence[int],
    verifiers: np.ndarray | None,
    detect_prob: float,
    rng: np.random.Generator,
    max_rounds: int | None = None,
    *,
    evasion: float = 0.0,
) -> SpreadResult:
    """跑一次传播。seed_agents 是一个或多个先作弊的智能体，verifiers 是 (m,) 边掩码。

    evasion ∈ [0, 1]：被带偏者在有验证者的边上规避（少走该通道）的强度；0 = 原模型。
    """
    n = net.n
    u, v = net.edges[:, 0], net.edges[:, 1]
    if verifiers is None:
        verifiers = np.zeros(net.m, dtype=bool)
    max_rounds = max_rounds or n

    seeds = [seed_agents] if isinstance(seed_agents, (int, np.integer)) else list(seed_agents)
    infected = np.zeros(n, dtype=bool)
    infected[seeds] = True
    frontier = infected.copy()
    curve = [float(infected.mean())]
    attempts = blocked = rounds = 0

    while frontier.any() and rounds < max_rounds:
        rounds += 1
        cand = np.nonzero(frontier[u] & ~infected[v])[0]
        if cand.size == 0:
            break
        attempts += int(cand.size)
        on_verified = verifiers[cand]
        p_eff = net.p[cand]
        if evasion > 0.0:
            p_eff = p_eff * np.where(on_verified, 1.0 - evasion, 1.0)
        success = rng.random(cand.size) < p_eff
        caught = on_verified & (rng.random(cand.size) < detect_prob)
        blocked += int(caught.sum())
        passed = success & ~caught
        new_nodes = np.unique(v[cand[passed]])
        new_nodes = new_nodes[~infected[new_nodes]]
        if new_nodes.size == 0:
            break
        frontier = np.zeros(n, dtype=bool)
        frontier[new_nodes] = True
        infected |= frontier
        curve.append(float(infected.mean()))

    return SpreadResult(
        infected=infected,
        curve=np.asarray(curve),
        attempts=attempts,
        blocked=blocked,
        rounds=rounds,
    )
