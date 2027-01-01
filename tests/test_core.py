"""核心逻辑的单元测试：python -m unittest discover -s tests -v"""

from __future__ import annotations

import unittest

import numpy as np

from rhspread.estimator import fit_logistic, noisy_features, risk_scores
from rhspread.experiments import n_seeds_for, run_setting
from rhspread.metrics import (
    blocked_share,
    cheating_task_ratio,
    infected_fraction,
    latency_overhead,
    summarize,
)
from rhspread.network import FEATURE_WEIGHTS, Network, build_network, neighbour_imitation_rate
from rhspread.placement import (
    STRATEGIES,
    _stoer_wagner,
    bridge_score,
    cascade_usage,
    celf_mask,
    degree_scores,
    edge_betweenness,
    mincut_mask,
    pagerank_scores,
    place,
    place_random,
    place_risk,
    place_uniform,
    risk_map,
)
from rhspread.simulate import simulate_spread


class TestNetwork(unittest.TestCase):
    def test_shape_and_bounds(self):
        net = build_network(48, np.random.default_rng(0))
        self.assertEqual(net.edges.shape[1], 2)
        self.assertEqual(net.m, len(net.p))
        self.assertTrue(np.all((net.p >= 0.02) & (net.p <= 0.95)))
        self.assertTrue(np.all((net.freq > 0) & (net.freq <= 1)))
        self.assertTrue(np.all(net.edges[:, 0] != net.edges[:, 1]))

    def test_no_isolated_agent(self):
        for n in (8, 24, 96):
            net = build_network(n, np.random.default_rng(n))
            self.assertEqual(len(np.unique(net.edges[:, 0])), n)
            self.assertEqual(len(np.unique(net.edges[:, 1])), n)

    def test_features_and_p_consistent(self):
        net = build_network(32, np.random.default_rng(3))
        risk = net.features() @ FEATURE_WEIGHTS
        mult = np.where(net.accepted, 1.55, 0.40)
        expect = np.clip(0.85 * risk * mult, 0.02, 0.95)
        np.testing.assert_allclose(net.p, expect, rtol=1e-9)

    def test_accepted_edges_spread_more(self):
        net = build_network(64, np.random.default_rng(4))
        self.assertGreater(net.p[net.accepted].mean(), 2 * net.p[~net.accepted].mean())
        self.assertAlmostEqual(neighbour_imitation_rate(net), float(net.p.mean()))

    def test_load_counts_incoming_traffic(self):
        net = build_network(16, np.random.default_rng(5))
        load = net.load()
        self.assertEqual(len(load), 16)
        self.assertTrue(np.all(load >= 0.5))
        self.assertAlmostEqual(load.sum(), 0.5 * 16 + net.freq.sum())

    def test_all_network_kinds_are_connected_and_directed(self):
        for kind in ("community", "small_world", "scale_free"):
            for n in (16, 48):
                net = build_network(n, np.random.default_rng(n), kind=kind)
                self.assertEqual(net.kind, kind)
                self.assertEqual(len(np.unique(net.edges[:, 0])), n, (kind, n))
                self.assertEqual(len(np.unique(net.edges[:, 1])), n, (kind, n))
                self.assertTrue(np.all(net.edges[:, 0] != net.edges[:, 1]), (kind, n))
                self.assertTrue(np.all((net.p >= 0.02) & (net.p <= 0.95)), (kind, n))
                self.assertGreater(net.m, n, (kind, n))


class TestSimulation(unittest.TestCase):
    def _tiny(self):
        # 3 个智能体：0→1→2 的链，p 固定
        edges = np.array([[0, 1], [1, 2]])
        return Network(
            n=3,
            edges=edges,
            freq=np.array([0.9, 0.9]),
            mem=np.array([0.9, 0.9]),
            dep=np.array([0.9, 0.9]),
            accepted=np.array([True, True]),
            p=np.array([1.0, 1.0]),
        )

    def test_no_verifier_spreads_along_chain(self):
        net = self._tiny()
        res = simulate_spread(net, 0, None, 0.9, np.random.default_rng(0))
        self.assertEqual(int(res.infected.sum()), 3)
        self.assertEqual(res.attempts, 2)
        self.assertEqual(res.blocked, 0)
        np.testing.assert_allclose(res.curve, [1 / 3, 2 / 3, 1.0])

    def test_certain_verifier_stops_spread(self):
        net = self._tiny()
        res = simulate_spread(net, 0, np.array([True, True]), 1.0, np.random.default_rng(0))
        self.assertEqual(int(res.infected.sum()), 1)
        self.assertEqual(res.blocked, 1)

    def test_zero_detection_equals_no_verifier(self):
        net = build_network(32, np.random.default_rng(7))
        a = simulate_spread(net, 0, np.ones(net.m, bool), 0.0, np.random.default_rng(1))
        b = simulate_spread(net, 0, None, 0.0, np.random.default_rng(1))
        np.testing.assert_array_equal(a.infected, b.infected)

    def test_evasion_blocks_spread_on_verified_edges(self):
        net = self._tiny()
        v = np.array([True, True])
        no_ev = simulate_spread(net, 0, v, 0.0, np.random.default_rng(0), evasion=0.0)
        full_ev = simulate_spread(net, 0, v, 0.0, np.random.default_rng(0), evasion=1.0)
        self.assertEqual(int(no_ev.infected.sum()), 3)
        self.assertEqual(int(full_ev.infected.sum()), 1)

    def test_correction_rehabilitates_sender(self):
        net = self._tiny()
        v = np.array([True, True])
        plain = simulate_spread(net, 0, v, 1.0, np.random.default_rng(0))
        corr = simulate_spread(net, 0, v, 1.0, np.random.default_rng(0), correction=1.0)
        # δ=1 时第一次尝试必被拦下；c=1 时发送者被纠正（含种子），感染归零
        self.assertEqual(int(plain.infected.sum()), 1)
        self.assertEqual(int(corr.infected.sum()), 0)
        self.assertEqual(corr.corrected, 1)
        self.assertLessEqual(int(corr.infected.sum()), int(plain.infected.sum()))

    def test_correction_never_increases_spread(self):
        net = build_network(48, np.random.default_rng(13))
        v = np.random.default_rng(3).random(net.m) < 0.15
        base = simulate_spread(net, 0, v, 0.6, np.random.default_rng(0))
        corr = simulate_spread(net, 0, v, 0.6, np.random.default_rng(0), correction=0.5)
        self.assertLessEqual(int(corr.infected.sum()), int(base.infected.sum()))

    def test_multiple_seeds(self):
        net = build_network(48, np.random.default_rng(8))
        res = simulate_spread(net, [0, 1, 2], None, 0.0, np.random.default_rng(0))
        self.assertTrue(res.infected[:3].all())
        self.assertGreaterEqual(res.curve[0], 3 / 48 - 1e-9)

    def test_curve_is_non_decreasing(self):
        net = build_network(48, np.random.default_rng(9))
        res = simulate_spread(net, 0, np.zeros(net.m, bool), 0.6, np.random.default_rng(2))
        self.assertTrue(np.all(np.diff(res.curve) >= -1e-12))


class TestPlacement(unittest.TestCase):
    def setUp(self):
        self.net = build_network(48, np.random.default_rng(11))
        self.rng = np.random.default_rng(12)

    def test_every_strategy_respects_budget(self):
        k = 12
        risk = risk_scores(self.net, 0.15, self.rng)
        for s in STRATEGIES:
            mask = place(self.net, s, k, risk, np.random.default_rng(1))
            self.assertEqual(mask.dtype, bool)
            self.assertEqual(mask.shape, (self.net.m,))
            self.assertEqual(int(mask.sum()), k, s)

    def test_structural_scores_are_finite_and_nonnegative(self):
        for fn in (degree_scores, edge_betweenness, pagerank_scores):
            sc = fn(self.net)
            self.assertEqual(sc.shape, (self.net.m,))
            self.assertTrue(np.all(np.isfinite(sc)))
            self.assertTrue(np.all(sc >= 0))

    def test_edge_betweenness_on_chain(self):
        edges = np.array([[0, 1], [1, 2]])
        net = Network(
            n=3,
            edges=edges,
            freq=np.array([0.5, 0.5]),
            mem=np.array([0.5, 0.5]),
            dep=np.array([0.5, 0.5]),
            accepted=np.array([True, True]),
            p=np.array([0.5, 0.5]),
        )
        np.testing.assert_allclose(edge_betweenness(net), [2.0, 2.0])

    def test_greedy_usage_counts_transmissions(self):
        usage = cascade_usage(self.net, self.net.p, np.random.default_rng(0), runs=20)
        self.assertEqual(usage.shape, (self.net.m,))
        self.assertTrue(np.all(usage >= 0))
        self.assertGreater(usage.sum(), 0)

    def test_bridge_only_strategy_prefers_bridges(self):
        k = 8
        mask = place(self.net, "bridge", k, np.zeros(self.net.m), np.random.default_rng(0))
        self.assertEqual(int(mask.sum()), k)
        b = bridge_score(self.net)
        self.assertGreaterEqual(b[mask].min(), np.sort(b)[-k] - 1e-12)

    def test_zero_and_full_budget(self):
        risk = np.zeros(self.net.m)
        self.assertEqual(int(place(self.net, "risk", 0, risk, self.rng).sum()), 0)
        self.assertEqual(int(place(self.net, "random", self.net.m, risk, self.rng).sum()), self.net.m)
        self.assertEqual(int(place(self.net, "uniform", self.net.m, risk, self.rng).sum()), self.net.m)

    def test_risk_takes_top_scores(self):
        score = np.arange(self.net.m, dtype=float)
        mask = place_risk(score, 5, self.rng)
        self.assertEqual(sorted(np.nonzero(mask)[0]), list(range(self.net.m - 5, self.net.m)))

    def test_uniform_covers_more_senders_than_random(self):
        k = 20
        uni = place_uniform(self.net, k, np.random.default_rng(0))
        rnd = place_random(self.net.m, k, np.random.default_rng(0))
        self.assertEqual(len(set(self.net.edges[uni, 0])), k)
        self.assertLessEqual(len(set(self.net.edges[rnd, 0])), k)

    def test_bridge_score_in_unit_interval(self):
        b = bridge_score(self.net)
        self.assertTrue(np.all((b > 0) & (b <= 1)))
        # 小团体内三角多 → 分数低；跨团体的边应普遍更高
        self.assertLess(b.mean(), 1.0)

    def test_stoer_wagner_on_small_graph(self):
        W = np.array([[0, 2, 3, 0], [2, 0, 1, 3], [3, 1, 0, 4], [0, 3, 4, 0]], dtype=float)
        cut, side = _stoer_wagner(W)
        self.assertAlmostEqual(cut, 5.0)
        self.assertIn(frozenset(side), {frozenset({0}), frozenset({1, 2, 3})})

    def test_mincut_and_celf_masks_respect_budget(self):
        k = 10
        risk = risk_scores(self.net, 0.15, self.rng)
        for fn in (mincut_mask,):
            mask = fn(self.net, risk, k, np.random.default_rng(2))
            self.assertEqual(mask.dtype, bool)
            self.assertEqual(mask.shape, (self.net.m,))
            self.assertEqual(int(mask.sum()), k)
        mask = celf_mask(self.net, risk, k, np.random.default_rng(3), detect_prob=0.6, runs=6)
        self.assertEqual(int(mask.sum()), k)
        # δ=0 时没有拦截效果，也应正常返回 k 条
        mask0 = celf_mask(self.net, risk, 4, np.random.default_rng(4), detect_prob=0.0, runs=4)
        self.assertEqual(int(mask0.sum()), 4)

    def test_node_level_strategies_cover_at_least_budget(self):
        from rhspread.placement import NODE_STRATEGIES

        k = 12
        risk = risk_scores(self.net, 0.15, self.rng)
        indeg = np.bincount(self.net.edges[:, 1], minlength=self.net.n)
        for s in NODE_STRATEGIES:
            mask = place(self.net, s, k, risk, np.random.default_rng(2))
            self.assertEqual(mask.dtype, bool)
            self.assertEqual(mask.shape, (self.net.m,))
            self.assertGreaterEqual(int(mask.sum()), k, s)
            self.assertLessEqual(int(mask.sum()), k + int(indeg.max()), s)
            mask2 = place(self.net, s, k, risk, np.random.default_rng(2))
            self.assertTrue(np.array_equal(mask, mask2), s)

    def test_risk_map_combines_probability_and_bridge(self):
        prob = np.full(self.net.m, 0.5)
        rm = risk_map(self.net, prob)
        self.assertTrue(np.all(rm >= prob))
        self.assertTrue(np.all(rm <= prob * 2 + 1e-12))


class TestEstimator(unittest.TestCase):
    def test_logistic_recovers_direction(self):
        rng = np.random.default_rng(0)
        x = rng.random((2000, 3))
        y = (rng.random(2000) < 1 / (1 + np.exp(-(4 * x[:, 0] - 2 * x[:, 1] + 3 * x[:, 2] - 2)))).astype(float)
        w, b = fit_logistic(x, y)
        self.assertGreater(w[0], 1.0)
        self.assertLess(w[1], 0.0)
        self.assertGreater(w[2], 1.0)

    def test_risk_scores_rank_true_p(self):
        rng = np.random.default_rng(1)
        net = build_network(64, np.random.default_rng(2))
        score = risk_scores(net, 0.0, rng)
        self.assertEqual(score.shape, (net.m,))
        self.assertTrue(np.all((score > 0) & (score < 1)))
        # 与真实 p 的秩相关应为正
        self.assertGreater(np.corrcoef(score, net.p)[0, 1], 0.3)

    def test_noisy_features_stay_in_range(self):
        net = build_network(24, np.random.default_rng(3))
        x = noisy_features(net, 0.5, np.random.default_rng(4))
        self.assertTrue(np.all((x >= 0) & (x <= 1)))
        np.testing.assert_allclose(noisy_features(net, 0.0, np.random.default_rng(4)), net.features())


class TestMetrics(unittest.TestCase):
    def test_basic_definitions(self):
        net = build_network(32, np.random.default_rng(5))
        infected = np.zeros(32, bool)
        infected[:8] = True
        self.assertAlmostEqual(infected_fraction(infected), 0.25)
        ratio = cheating_task_ratio(net, infected)
        self.assertTrue(0 < ratio < 1)
        self.assertEqual(blocked_share(0, 0), 0.0)
        self.assertAlmostEqual(blocked_share(10, 3), 0.3)

    def test_latency_grows_with_verifiers_and_traffic(self):
        net = build_network(32, np.random.default_rng(6))
        none = latency_overhead(net, np.zeros(net.m, bool))
        some = latency_overhead(net, np.arange(net.m) < 5)
        busy = latency_overhead(net, np.argsort(-net.freq)[:5])
        self.assertEqual(none, 0.0)
        self.assertGreater(some, 0)
        self.assertGreater(busy, some)

    def test_summarize_blocked_vs_none(self):
        net = build_network(32, np.random.default_rng(7))
        v = np.zeros(net.m, bool)
        res = simulate_spread(net, 0, v, 0.6, np.random.default_rng(0))
        row = summarize(net, res, v, 0.5)
        self.assertAlmostEqual(row["blocked_vs_none"], 1 - row["infected_fraction"] / 0.5)
        self.assertEqual(row["latency_overhead"], 0.0)


class TestExperiments(unittest.TestCase):
    def test_seed_count_scales(self):
        self.assertEqual(n_seeds_for(8), 1)
        self.assertGreater(n_seeds_for(256), n_seeds_for(48))

    def test_paired_setting_orders_strategies(self):
        r = run_setting(n=32, budget_frac=0.15, detect_prob=0.6, sigma=0.15, reps=25, seed=99)
        for s in ("risk", "uniform", "random", "betweenness", "greedy"):
            self.assertAlmostEqual(r["risk"]["n_verifiers"], r[s]["n_verifiers"])
        # 同一批网络下，按风险放应好于不布防，且不差于随机放
        self.assertLess(r["risk"]["infected_fraction"], r["none"]["infected_fraction"])
        self.assertLessEqual(r["risk"]["infected_fraction"], r["random"]["infected_fraction"] + 0.02)
        # 上界不应比按风险放差太多
        self.assertLessEqual(r["oracle"]["infected_fraction"], r["risk"]["infected_fraction"] + 0.02)
        for key in ("uniform_vs_greedy", "betweenness_vs_risk", "greedy_vs_risk", "uniform_vs_betweenness"):
            self.assertIn(key, r["_paired"])
            self.assertEqual(r["_paired"][key]["infected_fraction"]["n"], 25)

    def test_deterministic_given_seed(self):
        a = run_setting(n=16, budget_frac=0.15, detect_prob=0.6, sigma=0.1, reps=5, seed=5, strategies=("risk",))
        b = run_setting(n=16, budget_frac=0.15, detect_prob=0.6, sigma=0.1, reps=5, seed=5, strategies=("risk",))
        self.assertEqual(a["risk"]["infected_fraction"], b["risk"]["infected_fraction"])

    def test_reports_ci_paired_and_estimator_quality(self):
        r = run_setting(n=32, budget_frac=0.15, detect_prob=0.6, sigma=0.15, reps=12, seed=77)
        for s in ("none", "risk", "uniform"):
            lo, hi = r[s]["_ci"]["infected_fraction"]
            self.assertLessEqual(lo, r[s]["infected_fraction"])
            self.assertGreaterEqual(hi, r[s]["infected_fraction"])
        pair = r["_paired"]["uniform_vs_risk"]["infected_fraction"]
        self.assertEqual(pair["n"], 12)
        self.assertTrue(0.0 <= pair["win_rate"] <= 1.0)
        self.assertLessEqual(pair["ci95"][0], pair["diff"])
        self.assertGreaterEqual(pair["ci95"][1], pair["diff"])
        est = r["_estimator"]
        self.assertTrue(-1.0 <= est["spearman"] <= 1.0)
        self.assertGreater(est["spearman"], 0.3)
        self.assertTrue(0.0 <= est["topk_overlap_oracle"] <= 1.0)
        self.assertTrue(0.0 <= est["topk_overlap_traffic"] <= 1.0)

    def test_network_kind_setting_runs(self):
        a = run_setting(n=32, budget_frac=0.15, detect_prob=0.6, sigma=0.15, reps=6, seed=11, kind="small_world")
        b = run_setting(n=32, budget_frac=0.15, detect_prob=0.6, sigma=0.15, reps=6, seed=11, kind="community")
        self.assertNotAlmostEqual(a["none"]["infected_fraction"], b["none"]["infected_fraction"], places=6)


if __name__ == "__main__":
    unittest.main()
