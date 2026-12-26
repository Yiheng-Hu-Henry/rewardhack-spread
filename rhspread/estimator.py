"""从历史交互日志估每条连线的传播风险。

只有三项可观测特征（交互频率、共享记忆访问、任务依赖），没有真实 p_e。
做法：拿另一批同规模历史任务的边和「这条线上有没有传过去」的结果，
拟合一个逻辑回归，再用它给当前网络的每条边打风险分。
"""

from __future__ import annotations

import numpy as np

from .network import Network, build_network


def noisy_features(net: Network, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """历史日志里的特征是带噪声的观测值。"""
    x = net.features()
    if sigma <= 0:
        return x.copy()
    return np.clip(x + rng.normal(0, sigma, x.shape), 0.0, 1.0)


def fit_logistic(
    x: np.ndarray, y: np.ndarray, lr: float = 0.4, iters: int = 800, l2: float = 1e-3
) -> tuple[np.ndarray, float]:
    """全量梯度下降拟合逻辑回归，返回 (权重, 偏置)。"""
    x1 = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(x1.shape[1])
    for _ in range(iters):
        pr = 1.0 / (1.0 + np.exp(-(x1 @ w)))
        grad = x1.T @ (pr - y) / len(y) + l2 * w
        w -= lr * grad
    return w[:-1], float(w[-1])


def risk_scores(net: Network, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """用同分布的历史边拟合风险模型，再给当前网络每条边打分。"""
    hist = build_network(net.n, rng)
    x_hist = noisy_features(hist, sigma, rng)
    y_hist = (rng.random(hist.m) < hist.p).astype(float)
    w, b = fit_logistic(x_hist, y_hist)
    x_now = noisy_features(net, sigma, rng)
    return 1.0 / (1.0 + np.exp(-(x_now @ w + b)))
