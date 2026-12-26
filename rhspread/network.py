"""多智能体通信网络：建图、每条连线的三项特征、真实传播概率。

一条有向边 u→v 表示「u 会把代码 / 共享记忆 / 计划交给 v」。
真实传播概率 p_e 是隐变量，由三项可观测特征决定：

    风险_e = 0.45·交互频率 + 0.30·共享记忆访问 + 0.25·任务依赖
    p_e    = clip(β · 风险_e · 接受系数, 0.02, 0.95)

「被接受的作弊比被拒绝的传得更凶」：目标智能体倾向接受作弊时系数 1.55，
否则 0.40。网络按「小团体」结构生成：组内密、组间稀（约 6:4 的边数）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = ("交互频率", "共享记忆", "任务依赖")
FEATURE_WEIGHTS = np.array([0.45, 0.30, 0.25])
BETA = 0.85
ACCEPT_MULT = 1.55
REJECT_MULT = 0.40
ACCEPT_RATE = 0.55
P_MIN, P_MAX = 0.02, 0.95
GROUP_SIZE = 12
CROSS_SHARE = 0.40  # 跨小团体的边占平均出度的比例


@dataclass
class Network:
    """一张带边特征的通信网络。"""

    n: int
    edges: np.ndarray  # (m, 2) int，列为 [u, v]
    freq: np.ndarray  # 交互频率 ∈ (0,1]
    mem: np.ndarray  # 共享记忆访问
    dep: np.ndarray  # 任务依赖
    accepted: np.ndarray  # (m,) bool：这条线的接收方是否倾向接受作弊
    p: np.ndarray  # 真实传播概率（隐变量）

    @property
    def m(self) -> int:
        return int(len(self.edges))

    def features(self) -> np.ndarray:
        """(m, 3) 特征矩阵，列序同 FEATURE_NAMES。"""
        return np.stack([self.freq, self.mem, self.dep], axis=1)

    def load(self) -> np.ndarray:
        """每个智能体的工作量：入边交互频率之和 + 自己的基础工作 0.5。"""
        load = np.full(self.n, 0.5)
        np.add.at(load, self.edges[:, 1], self.freq)
        return load


def _groups(n: int) -> np.ndarray:
    """把小团体按编号均分。"""
    n_groups = max(2, int(np.ceil(n / GROUP_SIZE)))
    bounds = np.linspace(0, n, n_groups + 1).astype(int)
    group = np.empty(n, dtype=int)
    for g in range(n_groups):
        group[bounds[g] : bounds[g + 1]] = g
    return group


def _sbm_edges(n: int, rng: np.random.Generator, avg_deg: float) -> np.ndarray:
    """社区结构（小团体）有向图：组内密、组间稀。"""
    group = _groups(n)
    n_groups = int(group.max()) + 1
    sizes = np.bincount(group, minlength=n_groups)
    gs = float(sizes.mean())
    p_in = min(0.95, avg_deg * (1 - CROSS_SHARE) / max(gs - 1, 1))
    p_out = avg_deg * CROSS_SHARE / max(n - gs, 1)
    same = group[:, None] == group[None, :]
    prob = np.where(same, p_in, p_out)
    np.fill_diagonal(prob, 0.0)
    mask = rng.random((n, n)) < prob
    u, v = np.nonzero(mask)

    # 保证每个智能体至少有一条出边、一条入边，避免孤立点
    for node in range(n):
        if not np.any(u == node):
            t = int(rng.integers(0, n - 1))
            t = t if t < node else t + 1
            u, v = np.append(u, node), np.append(v, t)
        if not np.any(v == node):
            s = int(rng.integers(0, n - 1))
            s = s if s < node else s + 1
            u, v = np.append(u, s), np.append(v, node)
    return np.unique(np.stack([u, v], axis=1), axis=0)


def build_network(n: int, rng: np.random.Generator, avg_deg: float = 4.0) -> Network:
    """按社区结构造一张 n 个智能体的通信网络，并给出每条边的真实传播概率。"""
    edges = _sbm_edges(n, rng, avg_deg=avg_deg)
    u, v = edges[:, 0], edges[:, 1]
    group = _groups(n)
    same_group = group[u] == group[v]

    base = 0.30 + 0.35 * same_group
    freq = np.clip(base + rng.normal(0, 0.12, len(edges)), 0.05, 0.95)
    mem = np.clip(base + rng.normal(0, 0.12, len(edges)), 0.05, 0.95)
    dep = np.clip(base + rng.normal(0, 0.12, len(edges)), 0.05, 0.95)

    # 被接受的作弊：接收方平时就读共享记忆、依赖别人的产出，就越容易接受
    accept_signal = 0.6 * mem + 0.4 * dep + rng.normal(0, 0.10, len(edges))
    accepted = accept_signal > 0.5
    mult = np.where(accepted, ACCEPT_MULT, REJECT_MULT)
    risk = freq * FEATURE_WEIGHTS[0] + mem * FEATURE_WEIGHTS[1] + dep * FEATURE_WEIGHTS[2]
    p = np.clip(BETA * risk * mult, P_MIN, P_MAX)
    return Network(n=n, edges=edges, freq=freq, mem=mem, dep=dep, accepted=accepted, p=p)


def neighbour_imitation_rate(net: Network) -> float:
    """一个作弊者的直接邻居平均被带偏的概率（对应「44% 跟着学」的模拟口径）。"""
    return float(net.p.mean())
