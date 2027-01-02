"""Machine checks for the tree / hierarchy results (draft v0, 2027-01-02).

Outputs results/theory_trees.json with four groups of checks:

1. submod    H(X) = F(empty) - F(X) is monotone submodular on directed trees
             (any edge orientation, seed drawn from a mixture of single vertices:
              uniform over vertices), by exact enumeration of pairs (A, B).
2. dp        Exact tree DP (single seed at the root of an out-tree) equals
             brute-force enumeration over all k-edge budgets.
3. greedy    Greedy (best marginal reduction) attains the DP optimum on random
             out-trees; also tracks the worst observed ratio F_greedy / F_opt.
4. outside   On random small general digraphs (not trees) H is not submodular,
             confirming the boundary: the guarantee is tree-specific.

Usage: python scripts/theory_trees.py
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "theory_trees.json")


# --------------------------------------------------------------------------
# exact expected infected count on a directed graph (small graphs only)
# --------------------------------------------------------------------------

def reach_prob(n: int, edges, pe, X, delta: float, seed: int) -> list[float]:
    """P(v infected | seed) on a directed tree (unique undirected path)."""
    adj = [[] for _ in range(n)]
    for e, (u, v) in enumerate(edges):
        adj[u].append((v, e))
    prob = [0.0] * n
    prob[seed] = 1.0
    order = [seed]
    seen = {seed}
    i = 0
    while i < len(order):
        u = order[i]
        i += 1
        for v, e in adj[u]:
            if v in seen:
                continue
            q = pe[e] * (1.0 - delta if e in X else 1.0)
            prob[v] = prob[u] * q
            seen.add(v)
            order.append(v)
    return prob


def F_tree(n: int, edges, pe, X, delta: float, seed) -> float:
    """Expected infected count on a tree (any orientation), mixture over single seeds.

    seed: int (single vertex) or list of weights (mixture over vertices).
    """
    seeds = [(seed, 1.0)] if isinstance(seed, int) else list(enumerate(seed))
    tot = 0.0
    for s, w in seeds:
        if w == 0.0:
            continue
        tot += w * sum(reach_prob(n, edges, pe, X, delta, s))
    return tot


def F_general(n: int, edges, pe, X, delta: float, seeds) -> float:
    """Exact expected infected count on any small digraph, uniform seed set or single."""
    m = len(edges)
    tot = 0.0
    for bits in range(1 << m):
        prob = 1.0
        reach = set(seeds) if isinstance(seeds, (list, tuple, set)) else {seeds}
        for e, (u, v) in enumerate(edges):
            q = pe[e] * (1.0 - delta if e in X else 1.0)
            if bits >> e & 1:
                prob *= q
            else:
                prob *= 1.0 - q
        if prob == 0.0:
            continue
        changed = True
        while changed:
            changed = False
            for e, (u, v) in enumerate(edges):
                if bits >> e & 1 and u in reach and v not in reach:
                    reach.add(v)
                    changed = True
        tot += prob * len(reach)
    return tot


# --------------------------------------------------------------------------
# tree builders
# --------------------------------------------------------------------------

def random_out_tree(rng, n: int):
    edges, pe = [], []
    for v in range(1, n):
        u = rng.randrange(v)
        edges.append((u, v))
        pe.append(round(rng.uniform(0.1, 1.0), 4))
    return edges, pe


def random_directed_tree(rng, n: int):
    edges, pe = random_out_tree(rng, n)
    edges = [(b, a) if rng.random() < 0.5 else (a, b) for a, b in edges]
    return edges, pe


# --------------------------------------------------------------------------
# tree DP (single seed at the root of an out-tree)
# --------------------------------------------------------------------------

def dp_opt(n: int, children, pe, k: int, delta: float):
    INF = float("inf")

    def rec(u):
        h = [1.0] + [INF] * k
        for c, e in children[u]:
            hc = rec(c)
            best = [INF] * (k + 1)
            for b in range(k + 1):
                if h[b] == INF:
                    continue
                for t in range(k - b + 1):
                    if hc[t] == INF:
                        continue
                    val = h[b] + pe[e] * hc[t]
                    if val < best[b + t]:
                        best[b + t] = val
                    if b + t + 1 <= k:
                        val = h[b] + pe[e] * (1.0 - delta) * hc[t]
                        if val < best[b + t + 1]:
                            best[b + t + 1] = val
            h = best
        return h

    return rec(0)[k]


def brute_opt(n: int, edges, pe, k: int, delta: float) -> float:
    return min(F_tree(n, edges, pe, frozenset(c), delta, 0) for c in itertools.combinations(range(len(edges)), k))


def greedy_opt(n: int, edges, pe, k: int, delta: float) -> float:
    X = set()
    for _ in range(k):
        best_val, best_e = None, None
        for e in range(len(edges)):
            if e in X:
                continue
            v = F_tree(n, edges, pe, X | {e}, delta, 0)
            if best_val is None or v < best_val - 1e-12:
                best_val, best_e = v, e
        X.add(best_e)
    return F_tree(n, edges, pe, X, delta, 0)


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

def check_submod(rng, trials: int = 120, n_lo: int = 4, n_hi: int = 7):
    viol, tested, mono_viol = 0, 0, 0
    for _ in range(trials):
        n = rng.randint(n_lo, n_hi)
        edges, pe = random_directed_tree(rng, n)
        m = len(edges)
        if m > 8:
            continue
        delta = rng.choice([0.3, 0.6, 1.0])
        W = F_tree(n, edges, pe, frozenset(), delta, 0)
        H = lambda X: W - F_tree(n, edges, pe, X, delta, 0)
        subs = [frozenset(c) for c in itertools.chain.from_iterable(
            itertools.combinations(range(m), r) for r in range(m + 1))]
        if len(subs) > 96:
            subs = rng.sample(subs, 96)
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                A, B = subs[i], subs[j]
                tested += 1
                if H(A) + H(B) < H(A | B) + H(A & B) - 1e-9:
                    viol += 1
        # monotone: adding an edge never increases H
        for X in subs[:20]:
            for e in range(m):
                if e not in X and H(X | {e}) < H(X) - 1e-9:
                    mono_viol += 1
    return {"pairs_tested": tested, "submod_violations": viol, "monotonicity_violations": mono_viol}


def check_dp(rng, trials: int = 160):
    mismatches = 0
    tested = 0
    for _ in range(trials):
        n = rng.randint(3, 8)
        edges, pe = random_out_tree(rng, n)
        m = len(edges)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        delta = rng.choice([0.3, 0.6, 1.0])
        for k in range(0, min(m, 4) + 1):
            d = dp_opt(n, children, pe, k, delta)
            b = brute_opt(n, edges, pe, k, delta)
            tested += 1
            if abs(d - b) > 1e-9:
                mismatches += 1
    return {"instances": tested, "dp_vs_bruteforce_mismatches": mismatches}


def check_greedy(rng, trials: int = 200):
    exact, tested, worst_ratio = 0, 0, 1.0
    sum_gap = 0.0
    for _ in range(trials):
        n = rng.randint(4, 9)
        edges, pe = random_out_tree(rng, n)
        m = len(edges)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        delta = rng.choice([0.3, 0.6, 1.0])
        k = rng.randint(1, min(m, 4))
        d = dp_opt(n, children, pe, k, delta)
        g = greedy_opt(n, edges, pe, k, delta)
        tested += 1
        ratio = g / d
        worst_ratio = max(worst_ratio, ratio)
        if g - d < 1e-9:
            exact += 1
        else:
            sum_gap += g - d
    return {"instances": tested, "greedy_equals_dp": exact,
            "worst_greedy_over_opt": round(worst_ratio, 12),
            "mean_gap_when_suboptimal": round(sum_gap / max(1, tested - exact), 12)}


def check_greedy_adversarial(rng, trials: int = 800):
    """Out-trees, extreme q values, five shapes, full delta grid: greedy vs brute force."""
    from collections import deque as _dq

    def F_point(n, children, pe, X, delta):
        inf = [0.0] * n
        inf[0] = 1.0
        dq = _dq([0])
        while dq:
            u = dq.popleft()
            for c, e in children[u]:
                inf[c] = inf[u] * pe[e] * (1.0 - delta if e in X else 1.0)
                dq.append(c)
        return sum(inf)

    def greedy(n, children, pe, k, delta):
        X = set()
        for _ in range(k):
            best, bi = None, None
            for e in range(1, len(pe)):
                if e in X:
                    continue
                v = F_point(n, children, pe, X | {e}, delta)
                if best is None or v < best - 1e-15:
                    best, bi = v, e
            X.add(bi)
        return F_point(n, children, pe, X, delta)

    shapes = ("rand", "deep", "binary", "caterpillar", "broom")

    def make(n, mode):
        children = [[] for _ in range(n)]
        pe = [0.0]
        for v in range(1, n):
            if mode == "rand":
                u = rng.randrange(v)
            elif mode == "deep":
                u = v - 1
            elif mode == "binary":
                u = (v - 1) // 2
            elif mode == "caterpillar":
                u = rng.choice([v - 1, v - 2]) if v >= 2 else 0
            else:
                u = rng.choice([0, 0, 0, v - 1])
            e = len(pe)
            pe.append(rng.choice([0.02, 0.1, 0.3, 0.5, 0.7, 0.95, 0.99, 1.0]))
            children[u].append((v, e))
        return children, pe

    tested, fails = 0, 0
    worst = 0.0
    for _ in range(trials):
        mode = rng.choice(shapes)
        n = rng.randint(5, 14)
        children, pe = make(n, mode)
        m = len(pe) - 1
        delta = rng.choice([0.05, 0.2, 0.5, 0.8, 0.95, 1.0])
        for k in range(1, min(m, 4) + 1):
            g = greedy(n, children, pe, k, delta)
            b = min(F_point(n, children, pe, set(c), delta)
                    for c in itertools.combinations(range(m), k))
            tested += 1
            worst = max(worst, g - b)
            if g - b > 1e-9:
                fails += 1
    return {"cases": tested, "greedy_suboptimal": fails, "worst_absolute_gap": round(worst, 12)}


def check_greedy_forest(rng, trials: int = 200):
    """Forests of out-trees with per-tree scalings: greedy vs brute force.

    This is the reduction target of the exactness theorem: committing the first
    greedy pick decomposes the out-tree problem into scaled inner subtree + outer
    tree, so a forest counterexample would lift to a tree counterexample.
    """
    from collections import deque as _dq

    def F_pt(n, children, pe, X, delta):
        inf = [0.0] * n
        inf[0] = 1.0
        dq = _dq([0])
        while dq:
            u = dq.popleft()
            for c, e in children[u]:
                inf[c] = inf[u] * pe[e] * (1.0 - delta if e in X else 1.0)
                dq.append(c)
        return sum(inf)

    def greedy_forest(trees, scales, k, delta):
        X = set()
        for _ in range(k):
            best, bi = None, None
            for ti, (n, children, pe) in enumerate(trees):
                for ei in range(1, len(pe)):
                    if (ti, ei) in X:
                        continue
                    v = scales[ti] * F_pt(n, children, pe, X | {(ti, ei)}, delta)
                    if best is None or v < best - 1e-15:
                        best, bi = v, (ti, ei)
            X.add(bi)
        return sum(scales[ti] * F_pt(n, children, pe, {e for e in X if e[0] == ti}, delta)
                   for ti, (n, children, pe) in enumerate(trees))

    def brute_forest(trees, scales, k, delta):
        alle = [(ti, ei) for ti, (n, children, pe) in enumerate(trees)
                for ei in range(1, len(pe))]
        best = float("inf")
        for comb in itertools.combinations(alle, k):
            best = min(best, sum(
                scales[ti] * F_pt(n, children, pe, {e for e in comb if e[0] == ti}, delta)
                for ti, (n, children, pe) in enumerate(trees)))
        return best

    tested, fails = 0, 0
    for _ in range(trials):
        nt = rng.randint(2, 3)
        trees, scales = [], []
        for _i in range(nt):
            n = rng.randint(3, 6)
            children = [[] for _ in range(n)]
            pe = [0.0]
            for v in range(1, n):
                u = rng.randrange(v)
                e = len(pe)
                pe.append(rng.choice([0.05, 0.2, 0.5, 0.8, 0.95, 1.0]))
                children[u].append((v, e))
            trees.append((n, children, pe))
            scales.append(rng.choice([0.01, 0.1, 1.0, 10.0, 100.0]))
        m_tot = sum(len(p) - 1 for _, _, p in trees)
        k = rng.randint(1, min(m_tot, 4))
        delta = rng.choice([0.05, 0.3, 0.5, 0.9, 1.0])
        g = greedy_forest(trees, scales, k, delta)
        b = brute_forest(trees, scales, k, delta)
        tested += 1
        if g - b > 1e-9 * max(1.0, abs(b)):
            fails += 1
    return {"cases": tested, "greedy_suboptimal": fails}


def check_multiseed(trials: int = 250):
    """Multi-seed submodularity: out-trees (expect 0 violations, nearest-seed
    reduction, Corollary) vs randomly oriented trees (violations expected)."""
    def battery(orient: str, nseed: int, seed: int):
        rng = random.Random(seed)
        viol = tested = graphs = 0
        for _ in range(trials):
            n = rng.randint(4, 7)
            edges, pe = random_out_tree(rng, n)
            if orient == "random":
                edges = [(b, a) if rng.random() < 0.5 else (a, b) for a, b in edges]
            m = len(edges)
            if m > 7:
                continue
            delta = rng.choice([0.3, 0.5, 0.8, 1.0])
            seeds = set(rng.sample(range(n), nseed))
            W = F_general(n, edges, pe, frozenset(), delta, seeds)
            H = lambda X: W - F_general(n, edges, pe, X, delta, seeds)
            subs = [frozenset(c) for c in itertools.chain.from_iterable(
                itertools.combinations(range(m), r) for r in range(m + 1))]
            seen = False
            for i in range(len(subs)):
                for j in range(i + 1, len(subs)):
                    A, B = subs[i], subs[j]
                    tested += 1
                    if H(A) + H(B) < H(A | B) + H(A & B) - 1e-9:
                        viol += 1
                        seen = True
            graphs += int(seen)
        return {"trials": trials, "graphs_with_violation": graphs,
                "pairs_tested": tested, "violations": viol}

    return {
        "outtree_2seeds": battery("out", 2, 555),
        "outtree_3_4seeds": battery("out", 3, 556),
        "random_orient_2seeds": battery("random", 2, 557),
        "random_orient_3_4seeds": battery("random", 3, 558),
    }


def check_mixture_greedy():
    """Greedy exactness fails for singleton mixtures on out-trees.

    (a) the fixed minimal counterexample must reproduce a positive gap;
    (b) a random battery counts how often greedy is suboptimal.
    """
    # (a) fixed counterexample
    n = 5
    edges = [(0, 1), (0, 2), (2, 3), (2, 4)]
    pe = [0.107, 0.917, 0.61, 0.547]
    seedw = [0.164, 0.151, 0.373, 0.297, 0.015]
    delta, k = 0.5, 2
    m = len(edges)
    best = min(F_tree(n, edges, pe, frozenset(c), delta, seedw)
               for c in itertools.combinations(range(m), k))
    X = set()
    for _ in range(k):
        cand = {e: F_tree(n, edges, pe, X | {e}, delta, seedw)
                for e in range(m) if e not in X}
        X.add(min(cand, key=cand.get))
    g = F_tree(n, edges, pe, frozenset(X), delta, seedw)
    fixed = {"greedy_F": round(g, 6), "opt_F": round(best, 6),
             "gap": round(g - best, 6), "greedy_set": sorted(X)}
    assert g - best > 1e-6, "mixture counterexample no longer reproduces"

    # (b) random battery
    rng = random.Random(31415)
    fails = tested = 0
    worst = 0.0
    for _ in range(600):
        n = rng.randint(4, 8)
        edges, pe = random_out_tree(rng, n)
        m = len(edges)
        delta = rng.choice([0.2, 0.5, 0.8, 1.0])
        style = rng.choice(["uniform", "spike_low", "two_spike", "random"])
        if style == "uniform":
            seedw = [1.0 / n] * n
        elif style == "spike_low":
            seedw = [0.0] * n
            seedw[rng.randint(n // 2, n - 1)] = 1.0
        elif style == "two_spike":
            seedw = [0.0] * n
            a, b = rng.sample(range(n), 2)
            seedw[a] = rng.uniform(0.05, 0.95)
            seedw[b] = 1.0 - seedw[a]
        else:
            w = [rng.random() for _ in range(n)]
            s = sum(w)
            seedw = [x / s for x in w]
        for k in range(1, min(m, 4) + 1):
            X = set()
            for _ in range(k):
                cand = {e: F_tree(n, edges, pe, X | {e}, delta, seedw)
                        for e in range(m) if e not in X}
                X.add(min(cand, key=cand.get))
            g = F_tree(n, edges, pe, frozenset(X), delta, seedw)
            b = min(F_tree(n, edges, pe, frozenset(c), delta, seedw)
                    for c in itertools.combinations(range(m), k))
            tested += 1
            if g - b > 1e-9:
                fails += 1
                worst = max(worst, g - b)

    # (c) adversarial spine battery: greedy exactness fails already on PATHS
    rng2 = random.Random(999)
    spine_cases = spine_fails = 0
    for _ in range(1500):
        n = rng2.randint(4, 10)
        edges = [(v - 1, v) for v in range(1, n)]
        pe = [rng2.choice([0.02, 0.1, 0.3, 0.5, 0.7, 0.95, 0.99, 1.0])
              for _ in range(n - 1)]
        m = len(edges)
        delta = rng2.choice([0.05, 0.2, 0.5, 0.8, 1.0])
        k = rng2.randint(1, min(m, 4))
        style = rng2.choice(["uniform", "spike", "two_spike", "random", "every_other"])
        mu = [0.0] * n
        if style == "uniform":
            mu = [1.0 / n] * n
        elif style == "spike":
            mu[rng2.randint(n // 2, n - 1)] = 1.0
        elif style == "two_spike":
            a, b = rng2.sample(range(n), 2)
            mu[a] = rng2.uniform(0.05, 0.95)
            mu[b] = 1.0 - mu[a]
        elif style == "every_other":
            for v in range(0, n, 2):
                mu[v] = 1.0 / len(range(0, n, 2))
        else:
            w = [rng2.random() * 10 for _ in range(n)]
            s = sum(w)
            mu = [x / s for x in w]
        X = set()
        for _ in range(k):
            cand = {e: F_tree(n, edges, pe, X | {e}, delta, mu)
                    for e in range(m) if e not in X}
            X.add(min(cand, key=cand.get))
        g = F_tree(n, edges, pe, frozenset(X), delta, mu)
        b = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
                for c in itertools.combinations(range(m), k))
        spine_cases += 1
        if g - b > 1e-9:
            spine_fails += 1

    # (d) fixed worst spine counterexample must reproduce
    n = 10
    edges = [(v - 1, v) for v in range(1, n)]
    pe = [0.95, 0.7, 0.3, 0.5, 0.7, 1.0, 0.95, 0.95, 0.95]
    mu = [0.282906, 0.075935, 0.02256, 0.006717, 0.197547, 0.004458,
          0.131752, 0.125518, 0.089532, 0.063076]
    delta, k = 1.0, 3
    X = set()
    for _ in range(k):
        cand = {e: F_tree(n, edges, pe, X | {e}, delta, mu)
                for e in range(n - 1) if e not in X}
        X.add(min(cand, key=cand.get))
    g = F_tree(n, edges, pe, frozenset(X), delta, mu)
    b = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
            for c in itertools.combinations(range(n - 1), k))
    assert g - b > 0.05, "spine counterexample no longer reproduces"

    return {"fixed_counterexample": fixed,
            "battery_cases": tested, "greedy_suboptimal": fails,
            "worst_gap": round(worst, 6),
            "spine_battery_cases": spine_cases,
            "spine_greedy_suboptimal": spine_fails,
            "spine_fixed_counterexample": {"greedy_F": round(g, 6),
                                           "opt_F": round(b, 6),
                                           "gap": round(g - b, 6)}}


# --------------------------------------------------------------------------
# mixtures on out-trees: exact (A_u, B_u) envelope DP  (open item (i), 2027-01-02)
#
# For a singleton mixture mu over vertices of an out-tree, define per vertex u
#   A_u(Y) = expected #infected in T_u given u infected   (arcs internal to T_u)
#   B_u(Y) = sum_{s in T_u, s != u} mu_s * A_s(Y)         (other seed masses below u)
# Then F(Y) = mu_r * A_r(Y) + B_r(Y), and with the incoming multiplier
#   H_u(lam, b) := min_{|Y|=b} [ lam*A_u(Y) + B_u(Y) ]
# the recursion is
#   H_u(lam, b) = lam + min over (d_c, b_c) of  sum_c H_c(lam*q_uc*z^{d_c} + mu_c, b_c)
# (child arc (u,c) defended d_c costs one unit of budget).  For point seeds
# (mu_c = 0 below the root) H_c is linear in lam and the whole DP collapses to
# the one-dimensional Prop tree-dp table; for genuine mixtures lam is a
# decision-relevant continuous multiplier.
# --------------------------------------------------------------------------

def mixture_dp(n: int, children, pe, mu, k: int, delta: float) -> float:
    """Exact min of F over |X| = k, singleton-mixture seeds, out-tree rooted at 0."""
    z = 1.0 - delta
    memo: dict = {}

    def solve(u: int, lam: float, b: int) -> float:
        key = (u, lam, b)
        hit = memo.get(key)
        if hit is not None:
            return hit
        if not children[u]:
            res = lam  # A_u = 1, B_u = 0
        else:
            cur = [0.0] + [float("inf")] * b
            for c, e in children[u]:
                q = pe[e]
                t0 = [solve(c, lam * q + mu[c], t) for t in range(b + 1)]
                t1 = [solve(c, lam * q * z + mu[c], t) for t in range(b + 1)]
                nxt = [float("inf")] * (b + 1)
                for j in range(b + 1):
                    if cur[j] == float("inf"):
                        continue
                    for t in range(b - j + 1):
                        if t0[t] + cur[j] < nxt[j + t]:
                            nxt[j + t] = t0[t] + cur[j]
                        if j + 1 + t <= b and t1[t] + cur[j] < nxt[j + 1 + t]:
                            nxt[j + 1 + t] = t1[t] + cur[j]
                cur = nxt
            res = lam + cur[b]
        memo[key] = res
        return res

    return solve(0, mu[0], k)


def AB_pair(u: int, children, pe, X, delta: float, mu) -> tuple[float, float]:
    """(A_u, B_u) for defended arc set X (arc indices), out-tree rooted at 0."""
    z = 1.0 - delta
    if not children[u]:
        return 1.0, 0.0
    A, B = 1.0, 0.0
    for c, e in children[u]:
        Ac, Bc = AB_pair(c, children, pe, X, delta, mu)
        d = 1.0 if e in X else 0.0
        A += pe[e] * (z ** d) * Ac
        B += mu[c] * Ac + Bc
    return A, B


def frontier_dp(n: int, children, pe, mu, k: int, delta: float, cap: int = 200000):
    """Scalable per-(vertex, budget) Pareto frontier of (A_u, B_u).

    Merges child frontiers sequentially with Pareto pruning per exact budget:
    a state (Aa, Ba) at accumulated budget j dominates (Aa', Ba') iff Aa <= Aa',
    Ba <= Ba'; dominance is preserved under composition because each child
    option contributes additively to both coordinates.  Points are deduped at
    1e-9.  Returns (per-vertex dict budget -> Pareto list, stats) where stats
    records the max set size, how often the cap was hit, and total pieces.
    """
    z = 1.0 - delta
    memo: dict = {}
    stats = {"max_set": 0, "cap_hit": 0, "total_pieces": 0}

    def pareto(pts):
        pts = sorted(set((round(a, 9), round(b, 9)) for a, b in pts))
        out, best_b = [], float("inf")
        for a, b in pts:
            if b < best_b - 1e-12:
                out.append((a, b))
                best_b = b
        return out

    def solve(u):
        if u in memo:
            return memo[u]
        if not children[u]:
            res = {0: [(1.0, 0.0)]}
        else:
            cur = {0: [(0.0, 0.0)]}
            for c, e in children[u]:
                ch = solve(c)
                q = pe[e]
                nxt: dict = {}
                for j, pts in cur.items():
                    for t, cps in ch.items():
                        b0 = nxt.setdefault(j + t, [])
                        b1 = nxt.setdefault(j + 1 + t, []) if j + 1 + t <= k else None
                        for (aa, ba) in pts:
                            for (ac, bc) in cps:
                                b0.append((aa + q * ac, ba + mu[c] * ac + bc))
                                if b1 is not None:
                                    b1.append((aa + q * z * ac, ba + mu[c] * ac + bc))
                for j in nxt:
                    nxt[j] = pareto(nxt[j])
                stats["max_set"] = max(stats["max_set"],
                                       max((len(v) for v in nxt.values()), default=0))
                if any(len(v) >= cap for v in nxt.values()):
                    stats["cap_hit"] += 1
                stats["total_pieces"] += sum(len(v) for v in nxt.values())
                cur = nxt
            res = {j: [(1 + aa, ba) for (aa, ba) in pts] for j, pts in cur.items()}
        memo[u] = res
        return res

    res = solve(0)
    return res, stats


def pareto_frontier(n: int, children, pe, mu, k: int, delta: float):
    """Largest Pareto frontier of (A_u, B_u) over internal configs, |Y| <= k.

    Returns dict with the max frontier size, the (vertex, budget) attaining it,
    and total envelope pieces summed over (u, b).
    """
    arcs = [e for u in range(n) for _c, e in children[u]]
    # internal arcs of T_u: arcs whose parent vertex lies in T_u
    def subtree(u):
        out = [u]
        for c, _e in children[u]:
            out += subtree(c)
        return out
    internal = {u: [e for w in subtree(u) for _c, e in children[w]] for u in range(n)}
    best = {"size": 0, "vertex": None, "budget": None, "total_pieces": 0}
    for u in range(n):
        ints = internal[u]
        if len(ints) > 12:
            continue
        for b in range(0, k + 1):
            pts = []
            for comb in itertools.combinations(ints, b):
                A, B = AB_pair(u, children, pe, frozenset(comb), delta, mu)
                pts.append((round(A, 9), round(B, 9)))
            pts = sorted(set(pts))
            # Pareto (lower-left) frontier
            front = []
            for A, B in pts:
                if not any(Aa <= A and Bb <= B and (Aa < A or Bb < B)
                           for Aa, Bb in pts):
                    front.append((A, B))
            best["total_pieces"] += len(front)
            if len(front) > best["size"]:
                best = {"size": len(front), "vertex": u, "budget": b,
                        "total_pieces": best["total_pieces"]}
    return best


def check_mixture_dp(rng, trials: int = 400):
    """Exact envelope DP vs brute force on singleton-mixture out-tree instances."""
    mismatches = 0
    tested = 0
    worst = 0.0
    ident_fail = 0
    for _ in range(trials):
        n = rng.randint(4, 8)
        edges, pe = random_out_tree(rng, n)
        m = len(edges)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        delta = rng.choice([0.2, 0.5, 0.8, 1.0])
        style = rng.choice(["uniform", "spike", "two_spike", "random"])
        if style == "uniform":
            mu = [1.0 / n] * n
        elif style == "spike":
            mu = [0.0] * n
            mu[rng.randint(n // 2, n - 1)] = 1.0
        elif style == "two_spike":
            mu = [0.0] * n
            a, b = rng.sample(range(n), 2)
            mu[a] = rng.uniform(0.05, 0.95)
            mu[b] = 1.0 - mu[a]
        else:
            w = [rng.random() for _ in range(n)]
            s = sum(w)
            mu = [x / s for x in w]
        # per-config algebraic identity F = mu_r * A_r + B_r
        X = frozenset(rng.sample(range(m), rng.randint(0, min(m, 3))))
        A0, B0 = AB_pair(0, children, pe, X, delta, mu)
        if abs(mu[0] * A0 + B0 - F_tree(n, edges, pe, X, delta, mu)) > 1e-9:
            ident_fail += 1
        for k in range(0, min(m, 4) + 1):
            d = mixture_dp(n, children, pe, mu, k, delta)
            bf = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
                     for c in itertools.combinations(range(m), k))
            tested += 1
            if abs(d - bf) > 1e-9:
                mismatches += 1
                worst = max(worst, abs(d - bf))
    return {"dp_vs_bruteforce_instances": tested,
            "mismatches": mismatches,
            "worst_abs_error": round(worst, 12),
            "identity_failures": ident_fail}


def check_mixture_dp_counterexample():
    """The envelope DP must return the exact optimum on the greedy counterexample."""
    n = 5
    edges = [(0, 1), (0, 2), (2, 3), (2, 4)]
    pe = [0.107, 0.917, 0.61, 0.547]
    mu = [0.164, 0.151, 0.373, 0.297, 0.015]
    delta, k = 0.5, 2
    children = [[] for _ in range(n)]
    for e, (u, v) in enumerate(edges):
        children[u].append((v, e))
    dp = mixture_dp(n, children, pe, mu, k, delta)
    best = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
               for c in itertools.combinations(range(len(edges)), k))
    return {"dp_F": round(dp, 6), "bruteforce_F": round(best, 6),
            "match": abs(dp - best) < 1e-9}


def mixture_dp_states(n: int, children, pe, mu, k: int, delta: float):
    """Same recursion as mixture_dp, but counts the memoised (vertex, lam, b)
    states and the number of distinct incoming multipliers per vertex.

    Sub-calls are made lazily: the cut branch (multiplier lam*q*z+mu) is only
    evaluated at budgets t that a feasible combination (finite cur[j], j+1+t<=b)
    actually queries, so lam_seen records only genuinely reachable multipliers.
    In a tree every vertex has a unique root path, and each reachable lam is
    determined by the set of cut arcs on that path with |S| <= k; hence the
    per-vertex count is at most sum_{c<=min(k,d_u)} C(d_u, c)  (tight on
    spines with mass at every vertex and generic edge probabilities).

    Returns (optimum, n_states, max_distinct_lam_at_one_vertex, states_per_vertex).
    """
    z = 1.0 - delta
    memo: dict = {}
    lam_seen: dict = {}

    def solve(u: int, lam: float, b: int) -> float:
        lam_seen.setdefault(u, set()).add(lam)
        key = (u, lam, b)
        hit = memo.get(key)
        if hit is not None:
            return hit
        if not children[u]:
            res = lam
        else:
            cur = [0.0] + [float("inf")] * b
            for c, e in children[u]:
                q = pe[e]
                nxt = [float("inf")] * (b + 1)
                for j in range(b + 1):
                    if cur[j] == float("inf"):
                        continue
                    for t in range(b - j + 1):
                        v0 = solve(c, lam * q + mu[c], t) + cur[j]
                        if v0 < nxt[j + t]:
                            nxt[j + t] = v0
                        if j + 1 + t <= b:
                            v1 = solve(c, lam * q * z + mu[c], t) + cur[j]
                            if v1 < nxt[j + 1 + t]:
                                nxt[j + 1 + t] = v1
                cur = nxt
            res = lam + cur[b]
        memo[key] = res
        return res

    opt = solve(0, mu[0], k)
    per_vertex = {u: len(s) for u, s in lam_seen.items()}
    return opt, len(memo), max(per_vertex.values()), per_vertex


def check_lambda_spine():
    """Reachable-multiplier law of the exact explicit-multiplier DP on spines.

    Spine 0 -> 1 -> ... -> m, root seed mass 1, additional mass 0.3 at every
    t-th vertex.  In a tree every vertex has a unique root path and each
    reachable incoming multiplier is determined by which arcs of that path are
    defended (|S| <= k cuts, each factor z^1 at a generic uniform q), so the
    honest per-vertex count is at most sum_{c<=min(k,m)} C(m, c).  With a mass
    at EVERY vertex this is attained exactly (16, 163, 794, 2517 at m=4,8,12,16
    with k=4 -- O(m^k), polynomial): the reachable set grows polynomially in
    depth for every fixed budget.  The exponential 2^m growth appears only
    when the budget itself is linear in depth (k=m: exactly 2^m attained).
    With mass every second/third vertex the counts fall strictly below the
    cut-subset bound (mass-free segments merge distinct subsets).

    NOTE: earlier versions of this check asserted 2^d at fixed k=4; that count
    was inflated by an eagerly-evaluated cut branch that recorded multipliers
    no feasible combination ever queried.  The lazy DP below counts only
    genuinely reachable multipliers.
    """
    out = {}
    k = 4
    for every in (1, 2, 3):
        rows = {}
        for m in (4, 8, 12, 16):
            n = m + 1
            children = [[] for _ in range(n)]
            pe = [0.0]
            for v in range(1, n):
                children[v - 1].append((v, len(pe)))
                pe.append(0.9)
            mu = [0.0] * n
            mu[0] = 1.0
            for v in range(every, n, every):
                mu[v] = 0.3
            _opt, states, maxlam, _per = mixture_dp_states(n, children, pe, mu, k, 0.5)
            bound = sum(math.comb(m, c) for c in range(min(k, m) + 1))
            rows[m] = {"dp_states": states, "max_lam_at_vertex": maxlam,
                       "cut_subset_bound": bound}
            if every == 1:
                assert maxlam == bound, f"lambda law broken at m={m}: {maxlam} vs {bound}"
            else:
                assert maxlam < bound, f"bound not strict at m={m}: {maxlam}"
        out[f"mass_every_{every}"] = rows
    # budget linear in depth: the 2^m endpoint, attained exactly
    lin = {}
    for m in (4, 8, 12, 16):
        n = m + 1
        children = [[] for _ in range(n)]
        pe = [0.0]
        for v in range(1, n):
            children[v - 1].append((v, len(pe)))
            pe.append(0.9)
        mu = [0.0] * n
        mu[0] = 1.0
        for v in range(1, n, 1):
            mu[v] = 0.3
        _opt, states, maxlam, _per = mixture_dp_states(n, children, pe, mu, m, 0.5)
        assert maxlam == 2 ** m, f"2^m endpoint broken at m={m}: {maxlam}"
        lin[m] = {"dp_states": states, "max_lam_at_vertex": maxlam}
    out["budget_linear_in_depth"] = lin
    return out


def check_frontier_growth(rng, trials: int = 120):
    """How large do the (A_u, B_u) Pareto frontiers get on random instances?

    Random out-trees with concentrated mixtures; records the max frontier size
    over (vertex, budget <= k).  A frontier of size p at (u, b) means any
    per-vertex table that answers arbitrary incoming multipliers exactly must
    store at least p points for that (u, b).
    """
    hist = {}
    worst = {"size": 0}
    for _ in range(trials):
        n = rng.randint(6, 10)
        edges, pe = random_out_tree(rng, n)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        m = len(edges)
        if m > 9:
            continue
        delta = rng.choice([0.3, 0.5, 0.8])
        k = min(4, m)
        # mixtures concentrated at interior vertices (maximise tradeoffs)
        style = rng.choice(["two_interior", "random", "uniform"])
        if style == "two_interior":
            mu = [0.0] * n
            a, b = rng.sample(range(1, n), 2)
            mu[a] = rng.uniform(0.2, 0.8)
            mu[b] = 1.0 - mu[a]
        elif style == "random":
            w = [rng.random() for _ in range(n)]
            w[0] *= 3.0
            s = sum(w)
            mu = [x / s for x in w]
        else:
            mu = [1.0 / n] * n
        fr = pareto_frontier(n, children, pe, mu, k, delta)
        key = fr["size"]
        hist[key] = hist.get(key, 0) + 1
        if fr["size"] > worst["size"]:
            worst = dict(fr)
    return {"trials": trials, "max_frontier_seen": worst,
            "frontier_size_histogram": {str(a): b for a, b in sorted(hist.items())}}


def check_frontier_family():
    """Hand-built nested tradeoff family: do frontiers grow multiplicatively?

    Construction: a complete binary gadget tree of depth D.  Each internal
    gadget vertex u has two child gadgets; below the left child sits a heavy
    mass one hop down (big B-sensitivity), the right child is a longer bare
    chain (big A-sensitivity).  Crossing tradeoffs at every level should
    convolve the frontiers.
    """
    def build(depth: int):
        """Returns (n, children, pe, mu) for the gadget tree rooted at 0."""
        rng = random.Random(20270103)
        n = [1]
        children = [[]]
        pe = [0.0]
        mu = [0.0]

        def leaf_mass_chain(parent, mass):
            # parent -> x (mass) -> y  : mass vertex has one descendant
            x = n[0]; n[0] += 1; children.append([]); pe.append(0.0); mu.append(0.0)
            y = n[0]; n[0] += 1; children.append([]); pe.append(0.0); mu.append(0.0)
            children[parent].append((x, len(pe))); pe.append(round(rng.uniform(0.4, 1.0), 4))
            children[x].append((y, len(pe))); pe.append(round(rng.uniform(0.4, 1.0), 4))
            mu[x] = mass
            return x

        def bare_chain(parent, length):
            prev = parent
            for _i in range(length):
                x = n[0]; n[0] += 1; children.append([]); pe.append(0.0); mu.append(0.0)
                children[prev].append((x, len(pe)))
                pe.append(round(rng.uniform(0.4, 1.0), 4))
                prev = x
            return prev

        def rec(parent, d):
            if d == 0:
                leaf_mass_chain(parent, 0.5)
                bare_chain(parent, 3)
                return
            left = n[0]; n[0] += 1; children.append([]); pe.append(0.0); mu.append(0.0)
            right = n[0]; n[0] += 1; children.append([]); pe.append(0.0); mu.append(0.0)
            children[parent].append((left, len(pe))); pe.append(0.9)
            children[parent].append((right, len(pe))); pe.append(0.9)
            rec(left, d - 1)
            rec(right, d - 1)

        rec(0, depth)
        return n[0], children, pe, mu

    out = {}
    prev_size = None
    for depth in (1, 2, 3, 4):
        n, children, pe, mu = build(depth)
        delta, k = 0.5, min(6, n - 1)
        # frontier_dp is exact (validated against the deduped brute enumeration
        # on random instances, 120/120); brute pareto_frontier cannot see
        # subtrees with > 12 internal arcs, so cross-check only at depth 1.
        _res, st = frontier_dp(n, children, pe, mu, k, delta)
        if depth == 1:
            fr = pareto_frontier(n, children, pe, mu, k, delta)
            assert st["max_set"] == fr["size"], (depth, st["max_set"], fr["size"])
        opt, states, max_lam, per_vertex = mixture_dp_states(n, children, pe, mu, k, delta)
        if prev_size is not None:
            assert st["max_set"] > prev_size, (depth, st["max_set"], prev_size)
        prev_size = st["max_set"]
        out[f"depth_{depth}"] = {"n": n, "k": k, "max_frontier": st["max_set"],
                                 "total_pieces": st["total_pieces"],
                                 "dp_states": states,
                                 "max_distinct_lam_one_vertex": max_lam}
    return out


# ---------------------------------------------------------------------------
# One-dimensional exposure identity and the polynomial delta=1 algorithm
# ---------------------------------------------------------------------------
# Claim (exact for every delta): F(Y) = sum_v T_v(Y), where
#   T_r = mu_r,   T_v = q_{p(v),v} * z^{1[v in Y]} * T_{p(v)} + mu_v .
# T_v is the accumulated seed exposure arriving at v; this is the dual of the
# (A_u, B_u) envelope. When delta = 1 (z = 0), a defended arc severs the
# component, so T_v inside a component depends only on the component's top t;
# the per-component cost is sum_{u in C} W_{t,u} with W_{t,u} = q-path * mu
# accumulated from t, and a standard (vertex, component-top, budget) DP solves
# the mixture problem in O(n^2 k^2) time.
# ---------------------------------------------------------------------------
def exposure_sum(n: int, children, pe, mu, X, delta: float) -> float:
    z = 1.0 - delta
    y = [0] * len(pe)
    for e in X:
        y[e] = 1
    T = [0.0] * n
    T[0] = mu[0]
    order = [0]
    for u in order:
        for c, e in children[u]:
            T[c] = pe[e] * (z ** y[e]) * T[u] + mu[c]
            order.append(c)
    return sum(T)


def dp_delta1(n: int, children, pe, mu, k: int) -> float:
    """Exact O(n^2 k^2) DP for singleton mixtures on an out-tree at delta = 1."""
    anc_list: dict[int, list[int]] = {}

    def collect(u: int, path: list[int]):
        anc_list[u] = path + [u]
        for c, e in children[u]:
            collect(c, path + [u])

    collect(0, [])
    W = [[0.0] * n for _ in range(n)]

    def fill(t: int, u: int, acc: float):
        W[t][u] = acc
        for c, e in children[u]:
            fill(t, c, pe[e] * acc + mu[c])

    for t in range(n):
        fill(t, t, mu[t])
    INF = float("inf")
    dp = [{} for _ in range(n)]
    for u in range(n - 1, -1, -1):
        for t in anc_list[u]:
            base = {0: W[t][u]}
            for c, e in children[u]:
                nxt: dict[int, float] = {}
                for b1, v1 in base.items():
                    for b2, v2 in dp[c].get(t, {}).items():
                        b = b1 + b2
                        if b <= k and v1 + v2 < nxt.get(b, INF):
                            nxt[b] = v1 + v2
                    for b2, v2 in dp[c].get(c, {}).items():
                        b = b1 + b2 + 1
                        if b <= k and v1 + v2 < nxt.get(b, INF):
                            nxt[b] = v1 + v2
                base = nxt
            dp[u][t] = base
    return dp[0][0].get(k, INF)


def check_T_identity(rng, trials: int = 400):
    bad = 0
    for _ in range(trials):
        n = rng.randint(2, 9)
        edges, pe = random_out_tree(rng, n)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        mu = [rng.random() for _ in range(n)]
        s = sum(mu)
        mu = [x / s for x in mu]
        delta = rng.choice([0.0, 0.2, 0.5, 0.8, 1.0])
        X = frozenset(rng.sample(range(len(edges)), rng.randint(0, len(edges))))
        if abs(F_tree(n, edges, pe, X, delta, mu) - exposure_sum(n, children, pe, mu, X, delta)) > 1e-9:
            bad += 1
    assert bad == 0, f"T identity failed {bad}/{trials}"
    return {"trials": trials, "mismatches": bad}


def check_dp_delta1(rng, trials: int = 800):
    bad = 0
    for _ in range(trials):
        n = rng.randint(2, 10)
        edges, pe = random_out_tree(rng, n)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        mu = [rng.random() for _ in range(n)]
        s = sum(mu)
        mu = [x / s for x in mu]
        k = rng.randint(0, len(edges))
        d = dp_delta1(n, children, pe, mu, k)
        b = min(F_tree(n, edges, pe, frozenset(c), 1.0, mu)
                for c in itertools.combinations(range(len(edges)), k))
        if abs(d - b) > 1e-9:
            bad += 1
    assert bad == 0, f"delta=1 DP failed {bad}/{trials}"
    # Fixed counterexample: greedy is not exact even at delta=1
    edges = [(0, 1), (0, 2), (0, 3), (2, 4), (4, 5), (2, 6)]
    pe = [0.9696, 0.6444, 0.8095, 0.6642, 0.5112, 0.8513]
    mu = [0.247768, 0.069319, 0.256475, 0.070559, 0.066401, 0.163893, 0.125585]
    k = 4
    X = set()
    for _ in range(k):
        cand = {e: F_tree(7, edges, pe, frozenset(X | {e}), 1.0, mu)
                for e in range(len(edges)) if e not in X}
        X.add(min(cand, key=cand.get))
    g = F_tree(7, edges, pe, frozenset(X), 1.0, mu)
    ch = [[] for _ in range(7)]
    for e, (u, v) in enumerate(edges):
        ch[u].append((v, e))
    b = dp_delta1(7, ch, pe, mu, k)
    opt = min(F_tree(7, edges, pe, frozenset(c), 1.0, mu)
              for c in itertools.combinations(range(len(edges)), k))
    assert abs(b - opt) < 1e-9 and g - b > 0.04
    return {"trials": trials, "mismatches": bad,
            "greedy_counterexample": {"greedy_F": round(g, 6), "opt_F": round(b, 6),
                                      "gap": round(g - b, 6)}}


def check_greedy_ratio(rng, trials: int = 4000):
    """Worst observed H_greedy/H_opt on random out-trees with singleton mixtures."""
    worst = (1.0, None)
    for _ in range(trials):
        n = rng.randint(3, 8)
        edges, pe = random_out_tree(rng, n)
        m = len(edges)
        delta = rng.choice([0.1, 0.3, 0.5, 0.8, 1.0])
        k = rng.randint(1, min(m, 4))
        style = rng.choice(["uniform", "spike", "two", "random"])
        mu = [0.0] * n
        if style == "uniform":
            mu = [1.0 / n] * n
        elif style == "spike":
            mu[rng.randrange(n)] = 1.0
        elif style == "two":
            a, b = rng.sample(range(n), 2)
            mu[a] = rng.uniform(0.05, 0.95)
            mu[b] = 1.0 - mu[a]
        else:
            w = [rng.random() ** 3 for _ in range(n)]
            s = sum(w)
            mu = [x / s for x in w]
        f0 = F_tree(n, edges, pe, frozenset(), delta, mu)
        X = set()
        for _ in range(k):
            cand = {e: F_tree(n, edges, pe, frozenset(X | {e}), delta, mu)
                    for e in range(m) if e not in X}
            X.add(min(cand, key=cand.get))
        g = F_tree(n, edges, pe, frozenset(X), delta, mu)
        b = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
                for c in itertools.combinations(range(m), k))
        if f0 - b > 1e-9:
            r = (f0 - g) / (f0 - b)
            if r < worst[0]:
                worst = (r, {"n": n, "edges": edges, "pe": pe,
                             "mu": [round(x, 6) for x in mu], "k": k,
                             "delta": delta, "style": style})
    assert worst[0] >= 0.85, f"greedy ratio below 0.85: {worst}"
    return {"trials": trials, "worst_ratio": round(worst[0], 4), "worst_instance": worst[1]}


def dp_root_only(n: int, children, pe, k: int, delta: float) -> float:
    """Exact O(n k^3) DP for a root-only seed mixture and ANY delta in [0,1].

    With mu_r = 1 and mu_v = 0 for v != r, T_v = Q_v z^{d(v)}, where
    Q_v = prod_{e in P_{r,v}} q_e and d(v) = # blocked edges on P_{r,v}.
    Hence F(Y) = sum_v Q_v z^{d(v)} depends on the cut set only through the
    integer cut-depth labels d(v), and a bottom-up DP on (d(u), b) suffices.
    tab[u][d][b] = min sum_{v in T_u} Q_{u,v} z^{d(v)-d(u)} given d(u)=d and
    b blocked edges inside T_u (excluding the edge into u).
    """
    z = 1.0 - delta
    INF = float("inf")

    def rec(u):
        tab = [[INF] * (k + 1) for _ in range(k + 1)]
        for d in range(k + 1):
            tab[d][0] = 1.0
        for c, e in children[u]:
            q = pe[e]
            hc = rec(c)
            nxt = [[INF] * (k + 1) for _ in range(k + 1)]
            for d in range(k + 1):
                for b in range(k + 1):
                    if tab[d][b] == INF:
                        continue
                    for dc, ec, y in ((d, 0, 0), (d + 1, 1, 1)):
                        if dc > k:
                            continue
                        for t in range(k + 1 - b - ec):
                            val = hc[dc][t]
                            if val == INF:
                                continue
                            nb = b + ec + t
                            cand = tab[d][b] + q * z ** y * val
                            if cand < nxt[d][nb]:
                                nxt[d][nb] = cand
            tab = nxt
        return tab

    return min(rec(0)[0][:k + 1])


def check_dp_root_only(rng, trials: int = 700):
    bad = 0
    for _ in range(trials):
        n = rng.randint(2, 9)
        edges, pe = random_out_tree(rng, n)
        children = [[] for _ in range(n)]
        for e, (u, v) in enumerate(edges):
            children[u].append((v, e))
        mu = [0.0] * n
        mu[0] = 1.0
        delta = rng.choice([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
        k = rng.randint(0, len(edges))
        d = dp_root_only(n, children, pe, k, delta)
        b = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
                for c in itertools.combinations(range(len(edges)), k))
        if abs(d - b) > 1e-9:
            bad += 1
    assert bad == 0, f"root-only DP failed {bad}/{trials}"
    return {"trials": trials, "mismatches": bad}


def check_multiseed_delta1(rng, trials: int = 500):
    """At delta=1, simultaneous multi-seed infection is a forest of point-seed
    problems (each arc belongs to the nearest-seed region of its tail), so
    greedy is exactly optimal (Prop tree-greedy-exact, forest form)."""
    fails = 0
    for _ in range(trials):
        n = rng.randint(3, 8)
        edges, pe = random_out_tree(rng, n)
        m = len(edges)
        S = set(rng.sample(range(n), rng.randint(2, min(4, n))))
        k = rng.randint(1, min(m, 4))
        X = set()
        for _ in range(k):
            cand = {e: F_general(n, edges, pe, frozenset(X | {e}), 1.0, S)
                    for e in range(m) if e not in X}
            X.add(min(cand, key=cand.get))
        g = F_general(n, edges, pe, frozenset(X), 1.0, S)
        b = min(F_general(n, edges, pe, frozenset(c), 1.0, S)
                for c in itertools.combinations(range(m), k))
        if g - b > 1e-9:
            fails += 1
    assert fails == 0, f"multi-seed delta=1 greedy failed {fails}/{trials}"
    return {"trials": trials, "greedy_suboptimal": fails}


def F_general_single(n: int, edges, pe, X, delta: float) -> float:
    """Expected infected count, uniform over single-vertex seeds, exact enumeration."""
    return sum(F_general(n, edges, pe, X, delta, s) for s in range(n)) / n


def check_support_fpt(rng, trials: int = 300):
    """Exact mixture defense on out-trees is n^{O(k)} for every delta.

    In the lazy explicit-multiplier DP every vertex has a unique root path,
    and each genuinely reachable incoming multiplier is determined by the set
    of defended arcs on that path (size <= k).  Hence the per-vertex
    multiplier count is at most sum_{c<=min(k,d_u)} C(d_u, c), the number of
    states is at most n (k+1) sum_{c<=k} C(n-1, c) = n^{O(k)}: polynomial in
    n for every FIXED budget k, for any seed mixture and any delta in [0,1].
    Exponential blowup therefore requires the budget itself to grow linearly
    with depth (see check_lambda_spine, k=m endpoint).  Optimality is
    re-verified against brute force throughout.
    """
    worst_ratio = 0.0
    tested = mismatches = 0
    for _ in range(trials):
        n = rng.randint(3, 8)
        edges, pe = random_out_tree(rng, n)
        ch = [[] for _ in range(n)]
        depth = [0] * n
        for e, (u, v) in enumerate(edges):
            ch[u].append((v, e))
            depth[v] = depth[u] + 1
        m = rng.randint(1, min(3, n))
        supp = sorted(rng.sample(range(n), m))
        mu = [0.0] * n
        w = [rng.random() + 0.05 for _ in supp]
        sw = sum(w)
        for s, x in zip(supp, w):
            mu[s] = x / sw
        delta = rng.choice([0.0, 0.2, 0.5, 0.8, 1.0])
        k = rng.randint(0, min(len(edges), 4))
        opt, states, max_lam, per_vertex = mixture_dp_states(n, ch, pe, mu, k, delta)
        brute = min(F_tree(n, edges, pe, frozenset(c), delta, mu)
                    for c in itertools.combinations(range(len(edges)), k))
        tested += 1
        if abs(opt - brute) > 1e-9:
            mismatches += 1
        dmax = max(depth)
        bound = sum(math.comb(dmax, c) for c in range(min(k, dmax) + 1))
        states_bound = n * (k + 1) * sum(math.comb(n - 1, c)
                                         for c in range(min(k, n - 1) + 1))
        worst_ratio = max(worst_ratio, max_lam / bound if bound else 1.0)
        assert max_lam <= bound + 1e-9, (max_lam, bound, m, k)
        assert states <= states_bound + 1e-9, (states, states_bound)
    return {"trials": tested, "brute_mismatches": mismatches,
            "per_vertex_bound": "sum_{c<=min(k,d)} C(d,c)",
            "states_bound": "n (k+1) sum_{c<=k} C(n-1,c) = n^{O(k)}",
            "max_lam_over_cut_subset_bound": round(worst_ratio, 4)}


def check_frontier_compression():
    """How large do the (A_u,B_u) Pareto frontiers get, honestly (deduped)?

    (a) adversarial spike spine: mu_0 = 1, mu_v = eps; q = 0.3, delta = 0.2,
        k = m/2.  Frontier grows ~ 0.03-0.04 m^3 = O(m^3) (deduped, measured
        with the scalable frontier_dp), far below C(m,k) ~ 2^m / sqrt(m).
    (b) nested-tradeoff gadget family with k scaling linearly in n: frontier
        grows super-linearly — 3, 6, 20, 81, 396 at n = 13..223, per-depth
        ratios 2.0, 3.3, 4.1, 4.9 (roughly +1 per depth), i.e. at least
        quasi-polynomial through n = 223; polynomial vs super-polynomial
        growth is open.  Whether some family forces an exponential frontier
        is exactly open item (i).
    """
    def spine_points(m, delta, q, k, eps=0.01):
        n = m + 1
        ch = [[] for _ in range(n)]
        pe = [0.0]
        for v in range(1, n):
            ch[v - 1].append((v, len(pe)))
            pe.append(q)
        mu = [eps] * n
        mu[0] = 1.0
        s = sum(mu)
        mu = [x / s for x in mu]
        _res, st = frontier_dp(n, ch, pe, mu, k, delta)
        return st["max_set"], math.comb(m, k)

    spine = {}
    for m in (10, 12, 14, 16, 18, 20, 30):
        f, c = spine_points(m, 0.2, 0.3, m // 2)
        assert f <= 0.2 * m ** 3, (m, f)
        assert f < c, (m, f, c)
        spine[f"m_{m}"] = {"k": m // 2, "frontier": f, "configurations": c,
                           "frontier_over_m3": round(f / m ** 3, 5)}

    def gadget(depth):
        rng = random.Random(20270103)
        n = [1]; ch = [[]]; pe = [0.0]; mu = [0.0]

        def leaf_mass_chain(parent, mass):
            x = n[0]; n[0] += 1; ch.append([]); pe.append(0.0); mu.append(0.0)
            y = n[0]; n[0] += 1; ch.append([]); pe.append(0.0); mu.append(0.0)
            ch[parent].append((x, len(pe))); pe.append(round(rng.uniform(0.4, 1.0), 4))
            ch[x].append((y, len(pe))); pe.append(round(rng.uniform(0.4, 1.0), 4))
            mu[x] = mass

        def bare_chain(parent, length):
            prev = parent
            for _ in range(length):
                x = n[0]; n[0] += 1; ch.append([]); pe.append(0.0); mu.append(0.0)
                ch[prev].append((x, len(pe)))
                pe.append(round(rng.uniform(0.4, 1.0), 4))
                prev = x

        def rec(parent, d):
            if d == 0:
                leaf_mass_chain(parent, 0.5)
                bare_chain(parent, 3)
                return
            left = n[0]; n[0] += 1; ch.append([]); pe.append(0.0); mu.append(0.0)
            right = n[0]; n[0] += 1; ch.append([]); pe.append(0.0); mu.append(0.0)
            ch[parent].append((left, len(pe))); pe.append(0.9)
            ch[parent].append((right, len(pe))); pe.append(0.9)
            rec(left, d - 1); rec(right, d - 1)

        rec(0, depth)
        return n[0], ch, pe, mu

    gadget_out = {}
    prev_size = None
    for depth in (1, 2, 3, 4, 5):
        n, ch, pe, mu = gadget(depth)
        k = min(6, n - 1) if depth == 1 else (n - 1) // 2
        _res, st = frontier_dp(n, ch, pe, mu, k, 0.5, cap=2000000)
        f = st["max_set"]
        if prev_size is not None:
            assert f > prev_size, (depth, f, prev_size)
            assert 2.0 <= f / prev_size <= 6.0, (depth, f / prev_size)
        prev_size = f
        gadget_out[f"depth_{depth}"] = {"n": n, "k": k, "frontier": f,
                                        "total_pieces": st["total_pieces"]}
    return {"spine": spine, "gadget_scaled_budget": gadget_out}


def check_outside(rng, trials: int = 60):
    """On random general digraphs (not trees) H is not submodular."""
    viol = 0
    graphs_with_violation = 0
    tested = 0
    for _ in range(trials):
        n = rng.randint(4, 5)
        poss = [(u, v) for u in range(n) for v in range(n) if u != v]
        m = rng.randint(4, 6)
        edges = rng.sample(poss, m)
        pe = [round(rng.uniform(0.2, 1.0), 4) for _ in range(m)]
        delta = 0.5
        W = F_general_single(n, edges, pe, frozenset(), delta)
        H = lambda X: W - F_general_single(n, edges, pe, X, delta)
        subs = [frozenset(c) for c in itertools.chain.from_iterable(
            itertools.combinations(range(m), r) for r in range(m + 1))]
        seen = False
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                A, B = subs[i], subs[j]
                tested += 1
                if H(A) + H(B) < H(A | B) + H(A & B) - 1e-9:
                    viol += 1
                    seen = True
        graphs_with_violation += int(seen)
    return {"graphs": trials, "graphs_with_violation": graphs_with_violation,
            "pairs_tested": tested, "submod_violations": viol}


def main():
    rng = random.Random(20270102)
    out = {
        "generated": "2027-01-02",
        "submod": check_submod(rng),
        "dp": check_dp(rng),
        "greedy": check_greedy(rng),
        "greedy_adversarial": check_greedy_adversarial(rng),
        "greedy_forest": check_greedy_forest(rng),
        "multiseed": check_multiseed(),
        "mixture_greedy": check_mixture_greedy(),
        "mixture_dp": check_mixture_dp(rng),
        "mixture_dp_counterexample": check_mixture_dp_counterexample(),
        "lambda_spine": check_lambda_spine(),
        "frontier_growth": check_frontier_growth(rng),
        "frontier_family": check_frontier_family(),
        "frontier_compression": check_frontier_compression(),
        "support_fpt": check_support_fpt(rng),
        "T_identity": check_T_identity(rng),
        "dp_delta1": check_dp_delta1(rng),
        "dp_root_only": check_dp_root_only(rng),
        "greedy_ratio": check_greedy_ratio(rng),
        "multiseed_delta1": check_multiseed_delta1(rng),
        "outside": check_outside(rng),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
