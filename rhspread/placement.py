"""验证者放哪：同样多的验证者，只换位置。

十二种布防方式（预算 k 条边，均不知道初始作弊者是谁）：
- random       随机放 k 条边
- uniform      均匀放：每个智能体门口轮流放一个，摊到所有人身上
- degree       按节点度数（入度 + 出度）放，偏好枢纽节点
- pagerank     按节点 PageRank 放，偏好被很多路径指向的节点
- bridge       只看桥接（拓扑）：三角越少的边越像桥，纯拓扑消融
- traffic      只看交互频率（日志观测值），单信号消融
- risk         按风险放：估出来的传播概率 × (1 + 必经程度)
- betweenness  按边介数中心性放（纯拓扑基线，Brandes 算法）
- mincut       可部署最小割：p̂ 加权的全局最小割（Stoer-Wagner），对剩余分量递归切，直到用完预算
- greedy       贪心传播流量：用估计的传播概率 p̂ 模拟若干次随机起点的传播，
               按每条边被成功走过的次数挑前 k 条
- celf         CELF 阻断贪心：用 p̂ 预采样若干条传播链，按「直接最小化期望被带偏人数」做惰性贪心选边
- oracle       真实概率 oracle：用真实 p_e × (1 + 必经程度)，没有估计误差的对照

「必经程度」用边的三角数近似：三角少 = 处在小团体之间的桥上，传播绕不开；
三角多 = 团内边，绕路多。归一化成 (0,1]：桥边接近 1。
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .network import Network

STRATEGIES = (
    "risk",
    "uniform",
    "random",
    "traffic",
    "bridge",
    "degree",
    "betweenness",
    "pagerank",
    "mincut",
    "greedy",
    "celf",
    "oracle",
)
# 扫描实验（规模/结构/δ/噪声/预算）只跑这 10 种可控开销的策略；mincut 与 celf 只在主配置对照里
SWEEP_STRATEGIES = tuple(s for s in STRATEGIES if s not in ("mincut", "celf"))
# 节点级对照（验证者放在 agent 上，检查其全部入边；与边级同「被检查边数」预算）。只在粒度实验里用。
NODE_STRATEGIES = ("node_uniform", "node_risk", "node_greedy", "node_oracle")
STRATEGY_NAMES_CN = {
    "risk": "按风险放",
    "uniform": "均匀放",
    "random": "随机放",
    "traffic": "只看交互频率",
    "bridge": "只看桥接",
    "degree": "按度数放",
    "betweenness": "按介数放",
    "pagerank": "按 PageRank 放",
    "greedy": "贪心传播流量",
    "mincut": "可部署最小割",
    "celf": "CELF 阻断贪心",
    "oracle": "真实概率 oracle",
    "node_uniform": "节点级·随机",
    "node_risk": "节点级·风险分",
    "node_greedy": "节点级·贪心流量",
    "node_oracle": "节点级·oracle",
}
STRATEGY_NAMES_EN = {
    "risk": "Risk-ranked (ours)",
    "uniform": "Uniform",
    "random": "Random",
    "traffic": "Traffic-only",
    "bridge": "Bridge-only",
    "degree": "Degree",
    "betweenness": "Betweenness",
    "pagerank": "PageRank",
    "greedy": "Greedy flow",
    "mincut": "Min-cut (deployable)",
    "celf": "CELF blocking",
    "oracle": "Oracle (true p)",
    "node_uniform": "Node-level random",
    "node_risk": "Node-level risk",
    "node_greedy": "Node-level greedy",
    "node_oracle": "Node-level oracle",
}
BRIDGE_WEIGHT = 1.0  # 必经程度在风险分里的权重
GREEDY_RUNS = 30  # 贪心传播流量：每次估计模拟多少次随机起点的传播
CELF_RUNS = 12  # CELF 阻断贪心：目标函数预采样多少条传播链（公共随机数）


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


def degree_scores(net: Network) -> np.ndarray:
    """每条边两端节点的（入度 + 出度）之和。"""
    indeg = np.bincount(net.edges[:, 1], minlength=net.n)
    outdeg = np.bincount(net.edges[:, 0], minlength=net.n)
    deg = (indeg + outdeg).astype(float)
    return deg[net.edges[:, 0]] + deg[net.edges[:, 1]]


def edge_betweenness(net: Network, max_sources: int = 48) -> np.ndarray:
    """有向图边介数中心性（Brandes 算法）；n 超过 max_sources 时均匀抽源点近似。"""
    n = net.n
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for idx, (u, v) in enumerate(net.edges):
        adj[int(u)].append((int(v), idx))
    bc = np.zeros(net.m, dtype=float)
    if n <= max_sources:
        sources = list(range(n))
        scale = 1.0
    else:
        sources = sorted(set(np.linspace(0, n - 1, max_sources).round().astype(int).tolist()))
        scale = n / len(sources)
    for s in sources:
        stack: list[int] = []
        pred: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        sigma = np.zeros(n)
        sigma[s] = 1.0
        dist = np.full(n, -1)
        dist[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            stack.append(v)
            dv = dist[v]
            for w, eidx in adj[v]:
                if dist[w] < 0:
                    dist[w] = dv + 1
                    q.append(w)
                if dist[w] == dv + 1:
                    sigma[w] += sigma[v]
                    pred[w].append((v, eidx))
        delta = np.zeros(n)
        while stack:
            w = stack.pop()
            for v, eidx in pred[w]:
                c = sigma[v] / sigma[w] * (1.0 + delta[w])
                bc[eidx] += c
                delta[v] += c
    return bc * scale


def pagerank_scores(net: Network, alpha: float = 0.85, iters: int = 60) -> np.ndarray:
    """有向图节点 PageRank；每条边的分数是两端节点 PageRank 之和。"""
    n = net.n
    u, v = net.edges[:, 0], net.edges[:, 1]
    out = np.bincount(u, minlength=n).astype(float)
    pr = np.full(n, 1.0 / n)
    for _ in range(iters):
        contrib = np.zeros(n)
        np.add.at(contrib, v, pr[u] / np.maximum(out[u], 1.0))
        pr = (1.0 - alpha) / n + alpha * contrib
        total = pr.sum()
        if total > 0:
            pr /= total
    return pr[u] + pr[v]


def cascade_usage(
    net: Network, prob: np.ndarray, rng: np.random.Generator, runs: int = GREEDY_RUNS
) -> np.ndarray:
    """用概率 prob 模拟 runs 次随机起点的独立级联，统计每条边被成功走过的次数。"""
    n = net.n
    u, v = net.edges[:, 0], net.edges[:, 1]
    counts = np.zeros(net.m, dtype=float)
    for _ in range(runs):
        seed = int(rng.integers(n))
        infected = np.zeros(n, dtype=bool)
        infected[seed] = True
        frontier = infected.copy()
        while frontier.any():
            cand = np.nonzero(frontier[u] & ~infected[v])[0]
            if cand.size == 0:
                break
            ok = cand[rng.random(cand.size) < prob[cand]]
            if ok.size == 0:
                break
            counts[ok] += 1.0
            new_nodes = np.unique(v[ok])
            new_nodes = new_nodes[~infected[new_nodes]]
            if new_nodes.size == 0:
                break
            frontier = np.zeros(n, dtype=bool)
            frontier[new_nodes] = True
            infected |= frontier
    return counts


def _stoer_wagner(W: np.ndarray) -> tuple[float, set[int] | None]:
    """无向加权图全局最小割（Stoer-Wagner，O(n^3)）。返回 (割权重, 一侧节点集合)。"""
    n = W.shape[0]
    if n < 2:
        return 0.0, None
    g = W.astype(float).copy()
    groups: list[set[int]] = [{i} for i in range(n)]
    best = float("inf")
    best_side: set[int] | None = None
    while len(groups) > 1:
        k = len(groups)
        added = np.zeros(k, dtype=bool)
        w = np.zeros(k, dtype=float)
        prev = -1
        for it in range(k):
            masked = np.where(~added, w, -1.0)
            sel = int(np.argmax(masked))
            sel_w = float(w[sel])
            if it == k - 1:
                if sel_w < best:
                    best = sel_w
                    best_side = set(groups[sel])
                # 把最后一个点并入倒数第二个点
                g[prev, :] += g[sel, :]
                g[:, prev] = g[prev, :]
                g[prev, prev] = 0.0
                g = np.delete(np.delete(g, sel, 0), sel, 1)
                groups[prev] |= groups[sel]
                groups.pop(sel)
            else:
                added[sel] = True
                w = w + np.where(added, 0.0, g[sel])
                prev = sel
    return best, best_side


def mincut_mask(net: Network, prob: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """可部署最小割基线：p̂ 加权（无向化）的全局最小割，切掉后对剩余最大分量递归切，直到用完 k 条边。"""
    n, m = net.n, net.m
    mask = np.zeros(m, dtype=bool)
    if k <= 0:
        return mask
    u, v = net.edges[:, 0], net.edges[:, 1]
    active = np.ones(m, dtype=bool)
    while int(mask.sum()) < k and active.any():
        idx = np.nonzero(active)[0]
        W = np.zeros((n, n), dtype=float)
        for e in idx:
            a, b = int(u[e]), int(v[e])
            if a == b:
                continue
            W[a, b] += prob[e]
            W[b, a] += prob[e]
        nodes = np.nonzero(W.sum(axis=1) > 0)[0]
        if nodes.size < 2:
            break
        sub = W[np.ix_(nodes, nodes)]
        _, side_local = _stoer_wagner(sub)
        if not side_local:
            break
        side = {int(nodes[i]) for i in side_local}
        crossing = [int(e) for e in idx if (int(u[e]) in side) != (int(v[e]) in side)]
        if not crossing:
            break
        crossing.sort(key=lambda e: -prob[e])
        take = crossing[: max(0, k - int(mask.sum()))]
        mask[take] = True
        active[take] = False
    if int(mask.sum()) < k:
        scores = np.where(active, prob, -1.0)
        fill = _topk(scores, k - int(mask.sum()), rng)
        mask |= fill
    return mask


def celf_mask(
    net: Network,
    prob: np.ndarray,
    k: int,
    rng: np.random.Generator,
    detect_prob: float,
    runs: int = CELF_RUNS,
) -> np.ndarray:
    """CELF 阻断贪心：直接最小化期望被带偏人数（惰性贪心 / lazy greedy）。

    先用公共随机数预采样 runs 条传播链（随机起点 + 每条边一个阈值），
    对任意边集 M，边 e 的等效传播概率是 prob_e（不在 M）或 prob_e*(1-δ)（在 M），
    链上传播判定是 threshold < 等效概率。目标 f(M)=平均被带偏人数。
    """
    n, m = net.n, net.m
    mask = np.zeros(m, dtype=bool)
    if k <= 0:
        return mask
    if k >= m:
        mask[:] = True
        return mask
    u, v = net.edges[:, 0], net.edges[:, 1]
    seeds = rng.integers(0, n, size=runs)
    thr = rng.random((runs, m))
    keep = 1.0 - detect_prob

    def objective(cur: np.ndarray) -> float:
        total = 0
        for j in range(runs):
            frontier = np.zeros(n, dtype=bool)
            frontier[seeds[j]] = True
            infected = frontier.copy()
            while frontier.any():
                cand = np.nonzero(frontier[u] & ~infected[v])[0]
                if cand.size == 0:
                    break
                pe = np.where(cur[cand], prob[cand] * keep, prob[cand])
                ok = cand[thr[j, cand] < pe]
                if ok.size == 0:
                    break
                new = np.unique(v[ok])
                new = new[~infected[new]]
                if new.size == 0:
                    break
                frontier = np.zeros(n, dtype=bool)
                frontier[new] = True
                infected |= frontier
            total += int(infected.sum())
        return total / runs

    import heapq

    cur_obj = objective(mask)
    gains = np.empty(m, dtype=float)
    for e in range(m):
        mask[e] = True
        gains[e] = cur_obj - objective(mask)
        mask[e] = False
    heap = [(-float(gains[e]), int(e)) for e in range(m)]
    heapq.heapify(heap)
    chosen = 0
    while chosen < k and heap:
        neg_g, e = heapq.heappop(heap)
        if mask[e]:
            continue
        mask[e] = True
        new_obj = objective(mask)
        mask[e] = False
        g = cur_obj - new_obj
        if heap and g < -heap[0][0] - 1e-12:
            # 惰性 CELF：重算后的边际收益低于堆顶上界，放回堆里等下一轮
            heapq.heappush(heap, (-g, e))
            continue
        mask[e] = True
        cur_obj = new_obj
        chosen += 1
    if int(mask.sum()) < k:
        scores = np.where(mask, -1.0, prob)
        fill = _topk(scores, k - int(mask.sum()), rng)
        mask |= fill
    return mask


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


def node_level_mask(net: Network, strategy: str, k: int, risk: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """节点级布防：按节点分数降序选 agent，把它全部入边都纳入检查，直到覆盖 >= k 条边。

    覆盖的边数会略超 k（一次选整个 agent），因此与边级是「同被检查边数」的近似预算对照。
    """
    n, m = net.n, net.m
    mask = np.zeros(m, dtype=bool)
    if k <= 0:
        return mask
    in_edges = [np.nonzero(net.edges[:, 1] == v)[0] for v in range(n)]
    if strategy == "node_uniform":
        score = rng.random(n)
    elif strategy == "node_risk":
        score = np.zeros(n)
        np.add.at(score, net.edges[:, 1], risk_map(net, risk))
    elif strategy == "node_greedy":
        score = np.zeros(n)
        np.add.at(score, net.edges[:, 1], cascade_usage(net, risk, rng, runs=GREEDY_RUNS))
    elif strategy == "node_oracle":
        score = np.zeros(n)
        np.add.at(score, net.edges[:, 1], risk_map(net, net.p))
    else:
        raise ValueError(f"未知节点级策略：{strategy}")
    order = np.lexsort((rng.random(n), -score))
    for v in order:
        if int(mask.sum()) >= k:
            break
        mask[in_edges[v]] = True
    return mask


def place(
    net: Network,
    strategy: str,
    k: int,
    risk: np.ndarray,
    rng: np.random.Generator,
    freq_obs: np.ndarray | None = None,
    detect_prob: float = 0.6,
) -> np.ndarray:
    """统一入口：返回 (m,) bool 的验证者位置。

    risk 是日志估出来的传播概率 p̂（0~1），freq_obs 是日志里观测到的交互频率。
    所有策略都看不到初始作弊者是谁。
    """
    if strategy in NODE_STRATEGIES:
        return node_level_mask(net, strategy, k, risk, rng)
    if strategy == "risk":
        return place_risk(risk_map(net, risk), k, rng)
    if strategy == "uniform":
        return place_uniform(net, k, rng)
    if strategy == "random":
        return place_random(net.m, k, rng)
    if strategy == "traffic":
        return place_traffic(net.freq if freq_obs is None else freq_obs, k, rng)
    if strategy == "bridge":
        return _topk(bridge_score(net), k, rng)
    if strategy == "degree":
        return _topk(degree_scores(net), k, rng)
    if strategy == "betweenness":
        return _topk(edge_betweenness(net), k, rng)
    if strategy == "pagerank":
        return _topk(pagerank_scores(net), k, rng)
    if strategy == "mincut":
        return mincut_mask(net, risk, k, rng)
    if strategy == "greedy":
        return _topk(cascade_usage(net, risk, rng), k, rng)
    if strategy == "celf":
        return celf_mask(net, risk, k, rng, detect_prob)
    if strategy == "oracle":
        return _topk(risk_map(net, net.p), k, rng)
    raise ValueError(f"未知策略：{strategy}")
