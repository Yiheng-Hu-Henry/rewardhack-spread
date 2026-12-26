"""验证者放哪：同样多的验证者，只换位置。

策略（预算 k 条边）：
- risk      传播风险 = 估出来的传播概率 × 必经程度（连接小团体的桥边加权）
- uniform   均匀放：每个智能体门口轮流放一个，摊到所有人身上
- random    随机放 k 条边
- traffic   只看交互频率，挑最忙的 k 条边（消融对照）
- oracle    用真实 p_e × 必经程度 挑最高的 k 条边（理论上界，拿不到）

「必经程度」用边的三角数近似：三角少 = 处在小团体之间的桥上，传播绕不开；
三角多 = 团内边，绕路多。归一化成 (0,1]：桥边接近 1。
"""

from __future__ import annotations

import numpy as np

from .network import Network

STRATEGIES = ("risk", "uniform", "random", "traffic", "oracle")
STRATEGY_NAMES_CN = {
    "risk": "按风险放",
    "uniform": "均匀放",
    "random": "随机放",
    "traffic": "按交互频率放",
    "oracle": "真实概率上界",
}
BRIDGE_WEIGHT = 1.0  # 必经程度在风险分里的权重


def bridge_score(net: Network) -> np.ndarray:
    """每条边的「必经程度」∈ (0,1]：三角越少越接近 1。"""
    n = net.n
    adj = np.zeros((n, n), dtype=bool)
    adj[net.edges[:, 0], net.edges[:, 1]] = True
    adj |= adj.T
    u, v = net.edges[:, 0], net.edges[:, 1]
    triangles = (adj[u] & adj[v]).sum(axis=1).astype(float)
    return 1.0 / (1.0 + triangles)


def risk_map(net: Network, prob: np.ndarray) -> np.ndarray:
    """传播风险分 = 传播概率 × (1 + 权重 × 必经程度)。"""
    return prob * (1.0 + BRIDGE_WEIGHT * bridge_score(net))


def _topk(score: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """取分数最高的 k 个，并列时随机破平。"""
    m = len(score)
    mask = np.zeros(m, dtype=bool)
    if k <= 0:
        return mask
    if k >= m:
        mask[:] = True
        return mask
    order = np.lexsort((rng.random(m), -score))[:k]
    mask[order] = True
    return mask


def place_risk(risk: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return _topk(risk, k, rng)


def place_traffic(freq: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return _topk(freq, k, rng)


def place_random(m: int, k: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros(m, dtype=bool)
    if k <= 0:
        return mask
    mask[rng.choice(m, size=min(k, m), replace=False)] = True
    return mask


def place_uniform(net: Network, k: int, rng: np.random.Generator) -> np.ndarray:
    """均匀放：每个智能体门口轮流放一个（每个发送方挑一条出边），摊到所有人身上。"""
    m = net.m
    mask = np.zeros(m, dtype=bool)
    if k <= 0:
        return mask
    if k >= m:
        mask[:] = True
        return mask
    pools = [np.nonzero(net.edges[:, 0] == node)[0] for node in range(net.n)]
    pools = [p for p in pools if p.size]
    rng.shuffle(pools)
    filled = 0
    while filled < k and pools:
        nxt = []
        for pool in pools:
            if filled >= k:
                break
            j = int(rng.integers(pool.size))
            mask[pool[j]] = True
            pool = np.delete(pool, j)
            filled += 1
            if pool.size:
                nxt.append(pool)
        pools = nxt
    return mask


def place(
    net: Network,
    strategy: str,
    k: int,
    risk: np.ndarray,
    rng: np.random.Generator,
    freq_obs: np.ndarray | None = None,
) -> np.ndarray:
    """统一入口：返回 (m,) bool 的验证者位置。freq_obs 是日志里观测到的交互频率。"""
    if strategy == "risk":
        return place_risk(risk_map(net, risk), k, rng)
    if strategy == "uniform":
        return place_uniform(net, k, rng)
    if strategy == "random":
        return place_random(net.m, k, rng)
    if strategy == "traffic":
        return place_traffic(net.freq if freq_obs is None else freq_obs, k, rng)
    if strategy == "oracle":
        return _topk(risk_map(net, net.p), k, rng)
    raise ValueError(f"未知策略：{strategy}")
