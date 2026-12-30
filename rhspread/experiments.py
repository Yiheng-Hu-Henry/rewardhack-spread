"""九组实验：规模、漏洞类型、噪声、预算、网络结构、主对照、传播过程、多种子稳健性、边级 vs 节点级。

1. 网络规模扫描：8 → 1024 个智能体，同样预算下比较各布防方式
2. 漏洞类型：隐藏型（难检测）vs 明显型（好检测）
3. 估计噪声：历史日志的特征越糊，按风险放还能不能赢
4. 预算曲线：验证者从 0 加到 45% 的边
5. 网络结构：小团体 / 小世界 / 无标度
6. 主配置下的完整对照（5 种放法）
7. 传播过程：每一轮被带偏的比例怎么长起来
8. 多种子稳健性：主配置换 5 个随机种子，看排名与配对差是否稳定
9. 边级 vs 节点级：验证者放边上 vs 放 agent 上（同「被检查边数」预算）

每次配对实验都记录 95% 置信区间、逐次配对差值的均值与胜率，
以及风险估计本身的质量（与真实传播概率的秩相关、Top-k 重合度）。
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .estimator import noisy_features, risk_scores
from .metrics import infected_fraction, summarize
from .network import KINDS, build_network
from .placement import STRATEGIES, SWEEP_STRATEGIES, place, risk_map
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

SIZE_VALUES = (8, 12, 24, 48, 96, 192, 256, 512, 1024)
HIDDEN_VALUES = (0.2, 0.5, 0.85)
NOISE_VALUES = (0.0, 0.1, 0.2, 0.3, 0.5)
BUDGET_VALUES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45)
SEED_VALUES = (2026, 2027, 2028, 2029, 2030)  # 多种子稳健性：每个种子跑 120 reps 主配置

_KEYS = (
    "infected_fraction",
    "cheating_task_ratio",
    "blocked_share",
    "blocked_vs_none",
    "latency_overhead",
    "n_verifiers",
    "rounds",
)
_PAIRED_METRICS = ("infected_fraction", "cheating_task_ratio")
# 每种策略都与按风险放配对比较；另加均匀放 vs 风险/介数/贪心/oracle、不布防 vs 风险
PAIRS = (
    tuple((s, "risk") for s in STRATEGIES if s != "risk")
    + (("none", "risk"), ("uniform", "oracle"), ("uniform", "betweenness"), ("uniform", "greedy"),
       ("uniform", "mincut"), ("greedy", "celf"), ("uniform", "celf"),
       ("node_uniform", "uniform"), ("node_risk", "risk"), ("node_greedy", "greedy"),
       ("node_oracle", "oracle"), ("node_greedy", "node_risk"), ("node_greedy", "node_uniform"))
)


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in _KEYS}


def _ci95(values) -> list[float]:
    """均值的 95% 置信区间（正态近似，样本标准差）。"""
    arr = np.asarray(values, dtype=float)
    if arr.size <= 1:
        m = float(arr.mean()) if arr.size else 0.0
        return [m, m]
    half = 1.96 * float(arr.std(ddof=1)) / float(np.sqrt(arr.size))
    m = float(arr.mean())
    return [m - half, m + half]


def _paired(a, b) -> dict:
    """配对差 a - b：均值、95% CI、a 更优（数值更小）的胜率。"""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return {
        "diff": float(diff.mean()),
        "ci95": _ci95(diff),
        "win_rate": float(np.mean(diff < 0)),
        "n": int(diff.size),
    }


def _rank(x) -> np.ndarray:
    """平均秩（处理并列），返回 0 起的秩次。"""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def _spearman(a, b) -> float:
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _topk(scores, k: int) -> set[int]:
    k = max(1, min(k, len(scores)))
    return set(np.argsort(np.asarray(scores), kind="mergesort")[-k:].tolist())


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
    kind: str = "community",
    keep_curves: bool = False,
) -> dict:
    """在一种配置下做 reps 次配对实验（同一张网、同一批种子智能体、同一串随机数）。"""
    rows: dict[str, list[dict]] = defaultdict(list)
    curves: dict[str, list[np.ndarray]] = defaultdict(list)
    baseline: list[float] = []
    est_rows: list[dict] = []

    ss = np.random.SeedSequence(seed)
    for child in ss.spawn(reps):
        net_rng, risk_rng, pick_rng = (np.random.default_rng(s) for s in child.spawn(3))
        net = build_network(n, net_rng, avg_deg=avg_deg, kind=kind)
        risk = risk_scores(net, sigma, risk_rng)
        freq_obs = noisy_features(net, sigma, risk_rng)[:, 0]  # 日志里观测到的交互频率（同样带噪声）
        seeds = pick_rng.choice(n, size=n_seeds_for(n), replace=False)
        place_seed = int(pick_rng.integers(2**31))
        cascade_seed = int(pick_rng.integers(2**31))
        k = int(round(budget_frac * net.m))

        # 估计器质量：风险分和真实传播概率 / 只看频率的消融分，排序有多一致
        oracle_scores = risk_map(net, net.p)
        traffic_scores = risk_map(net, freq_obs)
        top_risk, top_oracle, top_traffic = _topk(risk, k), _topk(oracle_scores, k), _topk(traffic_scores, k)
        est_rows.append({
            "spearman": _spearman(risk, net.p),
            "topk_overlap_oracle": len(top_risk & top_oracle) / len(top_oracle),
            "topk_overlap_traffic": len(top_risk & top_traffic) / len(top_traffic),
        })

        none_mask = np.zeros(net.m, dtype=bool)
        base = simulate_spread(net, seeds, none_mask, detect_prob, np.random.default_rng(cascade_seed))
        base_inf = infected_fraction(base.infected)
        baseline.append(base_inf)
        rows["none"].append(summarize(net, base, none_mask, base_inf))
        if keep_curves:
            curves["none"].append(base.curve)

        for s in strategies:
            verifiers = place(net, s, k, risk, np.random.default_rng(place_seed), freq_obs=freq_obs,
                               detect_prob=detect_prob)
            res = simulate_spread(net, seeds, verifiers, detect_prob, np.random.default_rng(cascade_seed))
            rows[s].append(summarize(net, res, verifiers, base_inf))
            if keep_curves:
                curves[s].append(res.curve)

    out = {}
    for s in ["none", *strategies]:
        out[s] = _mean(rows[s])
        out[s]["_ci"] = {k: _ci95([r[k] for r in rows[s]]) for k in _KEYS}
    out["_paired"] = {}
    for a, b in PAIRS:
        if a in rows and b in rows:
            out["_paired"][f"{a}_vs_{b}"] = {
                m: _paired([r[m] for r in rows[a]], [r[m] for r in rows[b]]) for m in _PAIRED_METRICS
            }
    out["_estimator"] = {k: float(np.mean([r[k] for r in est_rows])) for k in est_rows[0]}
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
            strategies=SWEEP_STRATEGIES,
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
            strategies=SWEEP_STRATEGIES,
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
            strategies=SWEEP_STRATEGIES,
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
            strategies=SWEEP_STRATEGIES,
        )
    result["budget"] = {"values": list(BUDGET_VALUES), "by_frac": budget_by_frac}

    # 5. 网络结构：小团体 / 小世界 / 无标度（同一批随机种子，只换连边方式）
    kind_by_kind = {}
    for kd in KINDS:
        kind_by_kind[kd] = run_setting(
            n=n,
            budget_frac=budget_frac,
            detect_prob=detect_prob,
            sigma=sigma,
            reps=reps,
            seed=seed + 31001,
            avg_deg=avg_deg,
            kind=kd,
            strategies=SWEEP_STRATEGIES,
        )
    result["network_kind"] = {"kinds": list(KINDS), "by_kind": kind_by_kind}

    # 6. 主配置下的完整对照（5 种策略）
    result["headline"] = run_setting(
        n=n,
        budget_frac=budget_frac,
        detect_prob=detect_prob,
        sigma=sigma,
        reps=reps,
        seed=seed + 25001,
        avg_deg=avg_deg,
    )

    # 7. 传播过程：每一轮被带偏的比例
    dyn = run_setting(
        n=n,
        budget_frac=budget_frac,
        detect_prob=detect_prob,
        sigma=sigma,
        reps=reps,
        seed=seed + 25001,
        avg_deg=avg_deg,
        strategies=("risk", "uniform", "random", "betweenness", "greedy"),
        keep_curves=True,
    )
    curves = dyn.pop("_curves")
    result["dynamics"] = {
        "rounds": max(len(_mean_curve(cs)) for cs in curves.values()),
        "curves": {s: _mean_curve(cs) for s, cs in curves.items()},
        "final": {s: float(np.mean([c[-1] for c in cs])) for s, cs in curves.items()},
    }

    # 8. 多种子稳健性：主配置换 5 个种子（各 120 次配对），看方向是否稳定
    seed_by = {}
    for sd in SEED_VALUES:
        seed_by[str(sd)] = run_setting(
            n=n,
            budget_frac=budget_frac,
            detect_prob=detect_prob,
            sigma=sigma,
            reps=reps,
            seed=sd + 25001,  # 与 headline 同一偏移：sd=2026 即主配置那一批
            avg_deg=avg_deg,
            strategies=SWEEP_STRATEGIES,
        )
    result["seed_sweep"] = {"values": list(SEED_VALUES), "by_seed": seed_by}

    # 9. 边级 vs 节点级：同一批网/种子/随机数（seed 同 headline），只换粒度
    result["granularity"] = run_setting(
        n=n,
        budget_frac=budget_frac,
        detect_prob=detect_prob,
        sigma=sigma,
        reps=reps,
        seed=seed + 25001,
        avg_deg=avg_deg,
        strategies=("uniform", "risk", "betweenness", "greedy", "oracle",
                    "node_uniform", "node_risk", "node_greedy", "node_oracle"),
    )
    return result
