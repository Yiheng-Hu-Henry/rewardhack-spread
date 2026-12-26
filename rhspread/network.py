"""多智能体通信网络：建图、每条连线的三项特征、真实传播概率。

一条有向边 u→v 表示「u 会把代码 / 共享记忆 / 计划交给 v」。
真实传播概率 p_e 是隐变量，由三项可观测特征决定：

    风险_e = 0.45·交互频率 + 0.30·共享记忆访问 + 0.25·任务依赖
    p_e    = clip(β · 风险_e · 接受系数, 0.02, 0.95)

「被接受的作弊比被拒绝的传得更凶」：接收方平时就读共享记忆、依赖别人产出时，
系数 1.55，否则 0.40。

三种网络结构（用来检验结论是不是只在一种图上成立）：
- community   小团体：组内密、组间稀（主实验用）
- small_world 小世界：环形邻居 + 少量长程连线
- scale_free  无标度：新节点优先连到高度节点（有枢纽）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = ("交互频率", "共享记忆", "任务依赖")
FEATURE_WEIGHTS = np.array([0.45, 0.30, 0.25])
BETA = 0.85
ACCEPT_MULT = 1.55
REJECT_MULT = 0.40
P_MIN, P_MAX = 0.02, 0.95
GROUP_SIZE = 12
CROSS_SHARE = 0.40  # 跨小团体的边占平均出度的比例
KINDS = ("community", "small_world", "scale_free")
KIND_NAMES_CN = {
    "community": "小团体",
    "small_world": "小世界",
    "scale_free": "无标度",
}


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
    kind: str = "community"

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


def _fix_isolated(n: int, u: np.ndarray, v: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """保证每个智能体至少有一条出边、一条入边。"""
    for node in range(n):
        if not np.any(u == node):
            t = int(rng.integers(0, n - 1))
            t = t if t < node else t + 1
            u, v = np.append(u, node), np.append(v, t)
        if not np.any(v == node):
            s = int(rng.integers(0, n - 1))
            s = s if s < node else s + 1
            u, v = np.append(u, s), np.append(v, node)
    return u, v


def _community_edges(n: int, rng: np.random.Generator, avg_deg: float) -> np.ndarray:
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
    u, v = _fix_isolated(n, u, v, rng)
    return np.unique(np.stack([u, v], axis=1), axis=0)


def _small_world_edges(n: int, rng: np.random.Generator, avg_deg: float) -> np.ndarray:
    """小世界：环上每个节点连最近 k/2 个邻居（双向），再以 0.30 概率重连成长程边。"""
    k = max(2, int(round(avg_deg)))
    k -= k % 2
    edges = set()
    for i in range(n):
        for d in range(1, k // 2 + 1):
            j = (i + d) % n
            edges.add((min(i, j), max(i, j)))
    edges = list(edges)
    for idx, (a, b) in enumerate(edges):
        if rng.random() < 0.30:
            c = int(rng.integers(0, n))
            if c != a and c != b and (min(a, c), max(a, c)) not in edges:
                edges[idx] = (min(a, c), max(a, c))
    undirected = sorted(set(edges))
    # 互相说话的通道是双向的
    pairs = [(a, b) for (a, b) in undirected] + [(b, a) for (a, b) in undirected]
    u = np.array([p[0] for p in pairs], dtype=int)
    v = np.array([p[1] for p in pairs], dtype=int)
    u, v = _fix_isolated(n, u, v, rng)
    return np.unique(np.stack([u, v], axis=1), axis=0)


def _scale_free_edges(n: int, rng: np.random.Generator, avg_deg: float) -> np.ndarray:
    """无标度：BA 优先连接，出边随机定向。"""
    m = max(1, int(round(avg_deg)))  # 每个新节点连 m 条无向边 → 有向平均出度 ≈ m
    edges = [(i, j) for i in range(m + 1) for j in range(m + 1) if i != j]
    stubs = [i for i in range(m + 1) for _ in range(m)]
    for node in range(m + 1, n):
        targets = set()
        while len(targets) < min(m, node):
            targets.add(stubs[int(rng.integers(0, len(stubs)))])
        for t in targets:
            edges.append((node, t))
            stubs.extend([node, t])
    undirected = sorted({(min(a, b), max(a, b)) for a, b in edges})
    flip = rng.random(len(undirected)) < 0.5
    pairs = [(b, a) if f else (a, b) for (a, b), f in zip(undirected, flip)]
    u = np.array([p[0] for p in pairs], dtype=int)
    v = np.array([p[1] for p in pairs], dtype=int)
    u, v = _fix_isolated(n, u, v, rng)
    return np.unique(np.stack([u, v], axis=1), axis=0)


def build_network(n: int, rng: np.random.Generator, avg_deg: float = 4.0, kind: str = "community") -> Network:
    """造一张 n 个智能体的通信网络，并给出每条边的真实传播概率。"""
    if kind not in KINDS:
        raise ValueError(f"未知网络类型：{kind}")
    if kind == "community":
        edges = _community_edges(n, rng, avg_deg)
        group = _groups(n)
        same_group = group[edges[:, 0]] == group[edges[:, 1]]
        base = 0.30 + 0.35 * same_group
    elif kind == "small_world":
        edges = _small_world_edges(n, rng, avg_deg)
        # 环上近邻交互多、重连出来的长程边交互少
        gap = np.minimum(np.abs(edges[:, 0] - edges[:, 1]), n - np.abs(edges[:, 0] - edges[:, 1]))
        base = 0.30 + 0.30 * (gap <= max(2, int(avg_deg) // 2))
    else:
        edges = _scale_free_edges(n, rng, avg_deg)
        # 让高度节点的入边特征偏高：交互多、依赖强
        indeg = np.bincount(edges[:, 1], minlength=n)
        hub = np.clip(indeg[edges[:, 1]] / max(indeg.mean(), 1.0), 0.0, 2.0) / 2.0
        base = np.clip(0.30 + 0.35 * hub + rng.normal(0, 0.08, len(edges)), 0.05, 0.95)

    base = np.asarray(base, dtype=float)
    freq = np.clip(base + rng.normal(0, 0.12, len(edges)), 0.05, 0.95)
    mem = np.clip(base + rng.normal(0, 0.12, len(edges)), 0.05, 0.95)
    dep = np.clip(base + rng.normal(0, 0.12, len(edges)), 0.05, 0.95)

    # 被接受的作弊：接收方平时就读共享记忆、依赖别人的产出，就越容易接受
    accept_signal = 0.6 * mem + 0.4 * dep + rng.normal(0, 0.10, len(edges))
    accepted = accept_signal > 0.5
    mult = np.where(accepted, ACCEPT_MULT, REJECT_MULT)
    risk = freq * FEATURE_WEIGHTS[0] + mem * FEATURE_WEIGHTS[1] + dep * FEATURE_WEIGHTS[2]
    p = np.clip(BETA * risk * mult, P_MIN, P_MAX)
    return Network(n=n, edges=edges, freq=freq, mem=mem, dep=dep, accepted=accepted, p=p, kind=kind)


def neighbour_imitation_rate(net: Network) -> float:
    """一个作弊者的直接邻居平均被带偏的概率（对应「44% 跟着学」的模拟口径）。"""
    return float(net.p.mean())
