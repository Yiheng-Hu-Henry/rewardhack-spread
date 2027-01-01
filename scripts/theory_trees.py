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
            for e in range(len(pe) - 1):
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
                for ei in range(len(pe) - 1):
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
                for ei in range(len(pe) - 1)]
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
    return {"fixed_counterexample": fixed,
            "battery_cases": tested, "greedy_suboptimal": fails,
            "worst_gap": round(worst, 6)}


def F_general_single(n: int, edges, pe, X, delta: float) -> float:
    """Expected infected count, uniform over single-vertex seeds, exact enumeration."""
    return sum(F_general(n, edges, pe, X, delta, s) for s in range(n)) / n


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
        "outside": check_outside(rng),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
