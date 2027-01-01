"""Exact small-graph checks for the theory draft (Prop. 1-4, submodularity, oracle counterexample).

All computations are exact (enumeration of live-edge outcomes), no Monte Carlo.

Checks
  1. submodularity / diminishing returns of F(X) (expected infected with verifiers on X)
  2. monotonicity of F(X)  (X subset Y => F(Y) <= F(X))
  3. explicit counterexample: static oracle top-k is strictly suboptimal
  4. deterministic special case p=1, delta=1: brute-force check of the
     Densest-k-Subgraph reduction (optimum = k blocked set-edges + induced edges)
  5. triangle statistics of the repo's generated networks (bridge term degeneracy)
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT_DIR = os.path.join(REPO, "results")


def reach_counts(n: int, edges: list[tuple[int, int]], seed_mode: str = "uniform", fixed_seed: int = 0) -> np.ndarray:
    """For every live-edge outcome L (bitmask over m edges) return expected |reachable| over seeds."""
    m = len(edges)
    seeds = list(range(n)) if seed_mode == "uniform" else [fixed_seed]
    res = np.empty(1 << m, dtype=float)
    for L in range(1 << m):
        adj = [0] * n
        for e, (u, v) in enumerate(edges):
            if (L >> e) & 1:
                adj[u] |= 1 << v
        tot = 0
        for s in seeds:
            seen = 1 << s
            frontier = seen
            while frontier:
                nb = 0
                f = frontier
                while f:
                    low = f & -f
                    nb |= adj[low.bit_length() - 1]
                    f ^= low
                frontier = nb & ~seen
                seen |= frontier
            tot += bin(seen).count("1")
        res[L] = tot / len(seeds)
    return res


def all_F(n: int, edges: list[tuple[int, int]], p: np.ndarray, delta: float,
          seed_mode: str = "uniform", fixed_seed: int = 0) -> np.ndarray:
    """Exact F(X) for every verifier set X (bitmask over m edges)."""
    m = len(edges)
    r = reach_counts(n, edges, seed_mode, fixed_seed)
    bits = ((np.arange(1 << m)[:, None] >> np.arange(m)[None, :]) & 1).astype(float)  # (2^m, m) live-edge bits
    F = np.empty(1 << m, dtype=float)
    for X in range(1 << m):
        block = ((X >> np.arange(m)) & 1).astype(float)
        q = p * (1.0 - delta * block)
        prob = np.prod(np.where(bits == 1.0, q[None, :], 1.0 - q[None, :]), axis=1)
        F[X] = float(prob @ r)
    return F


def submod_and_monotone(F: np.ndarray, m: int) -> dict:
    idx = np.arange(1 << m)
    A = idx[:, None]
    B = idx[None, :]
    slack = F[A] + F[B] - F[A | B] - F[A & B]          # >= 0  <=> submodular
    # monotone: A subset B => F[A] >= F[B]
    subset = (A & B) == A
    mono = float(np.min((F[A] - F[B])[subset]))
    i, j = np.unravel_index(int(np.argmin(slack)), slack.shape)
    return {
        "min_submod_slack": float(slack.min()),
        "submodular": bool(slack.min() >= -1e-12),
        "n_violating_pairs": int((slack < -1e-12).sum()),
        "min_mono_slack": mono,
        "monotone": bool(mono >= -1e-12),
        "worst_pair": (int(i), int(j)),
    }


def triangle_counts(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    adj = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        adj[u, v] = True
        adj[v, u] = True
    out = np.zeros(len(edges), dtype=float)
    for e, (u, v) in enumerate(edges):
        out[e] = float((adj[u] & adj[v]).sum())
    return out


def main() -> None:
    rng = np.random.default_rng(20261231)
    out: dict = {"checks": {}}

    # ---------------------------------------------------------------- 0) hand example: submodularity violation
    # s->a (p=1), a->b (p=1), s->b (p=0.5); delta=1
    n0, e0 = 3, [(0, 1), (1, 2), (0, 2)]
    p0 = np.array([1.0, 1.0, 0.5])
    F0 = all_F(n0, e0, p0, 1.0)
    chk0 = submod_and_monotone(F0, 3)
    out["checks"]["hand_submod_example"] = {
        "graph": {"n": n0, "edges": e0, "p": p0.tolist(), "delta": 1.0},
        "F": {bin(X): float(v) for X, v in enumerate(F0)},
        **chk0,
        "violation": {
            "A_mask": int(chk0["worst_pair"][0]), "B_mask": int(chk0["worst_pair"][1]),
            "F_A": float(F0[chk0["worst_pair"][0]]), "F_B": float(F0[chk0["worst_pair"][1]]),
            "F_union": float(F0[chk0["worst_pair"][0] | chk0["worst_pair"][1]]),
            "F_inter": float(F0[chk0["worst_pair"][0] & chk0["worst_pair"][1]]),
            "F_A_plus_F_B": float(F0[chk0["worst_pair"][0]] + F0[chk0["worst_pair"][1]]),
            "F_union_plus_F_inter": float(F0[chk0["worst_pair"][0] | chk0["worst_pair"][1]] + F0[chk0["worst_pair"][0] & chk0["worst_pair"][1]]),
        },
    }

    # ---------------------------------------------------------------- 1) random small graphs: submodularity
    viol_graphs = 0
    nonmono = 0
    tested = 0
    first_viol = None
    for trial in range(120):
        n = int(rng.integers(5, 7))
        m = int(rng.integers(6, 9))
        all_e = [(u, v) for u in range(n) for v in range(n) if u != v]
        idx = rng.choice(len(all_e), size=m, replace=False)
        edges = [all_e[i] for i in idx]
        p = rng.uniform(0.2, 0.95, size=m)
        delta = float(rng.choice([0.5, 0.6, 1.0]))
        F = all_F(n, edges, p, delta)
        chk = submod_and_monotone(F, m)
        tested += 1
        if not chk["monotone"]:
            nonmono += 1
        if not chk["submodular"]:
            viol_graphs += 1
            if first_viol is None:
                first_viol = {"n": n, "edges": edges, "p": p.round(3).tolist(), "delta": delta, **chk}
    out["checks"]["random_graphs_submod"] = {
        "tested": tested,
        "graphs_with_violation": viol_graphs,
        "fraction_with_violation": viol_graphs / tested,
        "graphs_non_monotone": nonmono,
        "first_violation": first_viol,
    }

    # ---------------------------------------------------------------- 2) oracle counterexample
    def oracle_topk(n, edges, p, delta, k, seed_mode="uniform", fixed_seed=0):
        tri = triangle_counts(n, edges)
        score = p * (1.0 + 1.0 / (1.0 + tri))
        F = all_F(n, edges, p, delta, seed_mode, fixed_seed)
        order = np.argsort(-score, kind="stable")
        Xo = 0
        for e in order[:k]:
            Xo |= 1 << int(e)
        kbest, best_mask = float("inf"), 0
        for X in range(1 << len(edges)):
            if bin(X).count("1") == k and F[X] < kbest:
                kbest, best_mask = float(F[X]), X
        return {
            "scores": score.round(3).tolist(), "oracle_mask": Xo, "oracle_F": float(F[Xo]),
            "best_mask": best_mask, "best_F": float(kbest), "n": n,
        }

    # graph: s->a (dead end, p=0.95), s->b (p=0.8) -> c -> d -> e (chain, p=0.95)
    n1 = 6
    e1 = [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5)]
    p1 = np.array([0.95, 0.80, 0.95, 0.95, 0.95])
    out["checks"]["oracle_counterexample"] = {}
    for delta in (0.6, 1.0):
        for mode, fs in (("uniform", 0), ("fixed_s0", 0)):
            r = oracle_topk(n1, e1, p1, delta, 1, seed_mode=("uniform" if mode == "uniform" else "fixed"), fixed_seed=fs)
            out["checks"]["oracle_counterexample"][f"delta={delta}_{mode}"] = r

    # exhaustive tiny random search: how common are oracle counterexamples at k=1?
    oc_found = 0
    oc_tested = 0
    for trial in range(300):
        n = 4
        m = 4
        all_e = [(u, v) for u in range(n) for v in range(n) if u != v]
        idx = rng.choice(len(all_e), size=m, replace=False)
        edges = [all_e[i] for i in idx]
        p = rng.uniform(0.3, 0.95, size=m)
        r = oracle_topk(n, edges, p, 0.6, 1, "uniform")
        oc_tested += 1
        if r["oracle_F"] > r["best_F"] + 1e-9:
            oc_found += 1
    out["checks"]["random_oracle_suboptimal"] = {"tested": oc_tested, "found": oc_found, "n": 4, "m": 4, "k": 1, "delta": 0.6}

    # ---------------------------------------------------------------- 3) Densest-k-Subgraph reduction check
    # p=1, delta=1, fixed seed s=0; sets=vertices of G, elements=edges of G (each element in 2 sets)
    dks_ok = 0
    dks_tested = 0
    details = []
    for trial in range(12):
        pv = int(rng.integers(4, 6))          # number of sets/vertices
        pairs = list(itertools.combinations(range(pv), 2))
        q = int(rng.integers(2, min(5, len(pairs)) + 1))
        sel = rng.choice(len(pairs), size=q, replace=False)
        G_edges = [pairs[i] for i in sel]
        # build network nodes: 0 = s, 1..pv = set nodes, pv+1..pv+q = element nodes
        n = 1 + pv + q
        edges, kinds = [], []
        for i in range(pv):
            edges.append((0, 1 + i)); kinds.append(("set", i))
        for j, (a, b) in enumerate(G_edges):
            elem = 1 + pv + j
            edges.append((1 + a, elem)); kinds.append(("cross", a, j))
            edges.append((1 + b, elem)); kinds.append(("cross", b, j))
        m = len(edges)
        r = reach_counts(n, edges, seed_mode="fixed", fixed_seed=0)   # deterministic p=1, delta=1
        full = (1 << m) - 1
        for k in (2, 3):
            if k > pv:
                continue
            best = float("inf")
            for X in itertools.combinations(range(m), k):
                mask = 0
                for e in X:
                    mask |= 1 << e
                best = min(best, float(r[full ^ mask]))
            # formula: choose k vertices of G, saved = k + induced edges
            max_ind = 0
            for S in itertools.combinations(range(pv), k):
                ind = sum(1 for (a, b) in G_edges if a in S and b in S)
                max_ind = max(max_ind, ind)
            formula = n - (k + max_ind)
            ok = bool(abs(best - formula) < 1e-9)
            dks_ok += int(ok)
            dks_tested += 1
            details.append({"p": pv, "G_edges": G_edges, "k": k, "brute_force_min_infected": best,
                            "formula_n_minus_k_minus_induced": formula, "match": ok})
    out["checks"]["densest_k_subgraph_reduction"] = {"tested": dks_tested, "match": dks_ok, "details": details[:6]}

    # ---------------------------------------------------------------- 3b) Domination lemma check
    # Lemma (theory.tex): for every X, |X|=k, there is S, |S|=k, with |Inf(X_S)| <= |Inf(X)|.
    # Brute force on the same reduction instances: enumerate all X and all S.
    dom_tested = 0
    dom_ok = 0
    worst_slack = None
    for trial in range(12):
        pv = int(rng.integers(4, 6))
        pairs = list(itertools.combinations(range(pv), 2))
        q = int(rng.integers(2, min(5, len(pairs)) + 1))
        sel = rng.choice(len(pairs), size=q, replace=False)
        G_edges = [pairs[i] for i in sel]
        n = 1 + pv + q
        edges = [(0, 1 + i) for i in range(pv)]
        j = 0
        for (a, b) in G_edges:
            elem = 1 + pv + j
            edges.append((1 + a, elem))
            edges.append((1 + b, elem))
            j += 1
        m = len(edges)
        set_edge_idx = list(range(pv))
        r = reach_counts(n, edges, seed_mode="fixed", fixed_seed=0)
        full = (1 << m) - 1
        for k in (2, 3):
            if k > pv:
                continue
            for X in itertools.combinations(range(m), k):
                mask = 0
                for e in X:
                    mask |= 1 << e
                inf_X = float(r[full ^ mask])
                best_S = float("inf")
                for S in itertools.combinations(set_edge_idx, k):
                    s_mask = 0
                    for e in S:
                        s_mask |= 1 << e
                    best_S = min(best_S, float(r[full ^ s_mask]))
                slack = best_S - inf_X
                if worst_slack is None or slack < worst_slack[0]:
                    worst_slack = (slack, G_edges, k, X, best_S, inf_X)
                if best_S <= inf_X + 1e-9:
                    dom_ok += 1
                dom_tested += 1
    out["checks"]["domination_lemma"] = {
        "tested": dom_tested,
        "holds": dom_ok,
        "violations": dom_tested - dom_ok,
        "worst_slack": worst_slack,
    }

    # ---------------------------------------------------------------- 4) triangle statistics on repo networks
    from rhspread.network import build_network
    from rhspread.placement import bridge_score

    tri_stats = {}
    for kind in ("community", "small_world", "scale_free"):
        for n in (48, 192):
            net = build_network(n, np.random.default_rng(2026), kind=kind)
            adj = np.zeros((n, n), dtype=bool)
            adj[net.edges[:, 0], net.edges[:, 1]] = True
            adj |= adj.T
            u, v = net.edges[:, 0], net.edges[:, 1]
            tri = (adj[u] & adj[v]).sum(axis=1)
            tri_stats[f"{kind}_N{n}"] = {
                "m": int(net.m),
                "frac_edges_zero_triangles": float((tri == 0).mean()),
                "mean_triangles": float(tri.mean()),
                "mean_bridge": float(bridge_score(net).mean()),
            }
    out["checks"]["triangle_stats"] = tri_stats

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "theory_checks.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- print summary
    print("== hand submod example ==")
    print(" F(mask):", out["checks"]["hand_submod_example"]["F"])
    print(" submodular:", out["checks"]["hand_submod_example"]["submodular"],
          "| min slack:", round(out["checks"]["hand_submod_example"]["min_submod_slack"], 3),
          "| violating pairs:", out["checks"]["hand_submod_example"]["n_violating_pairs"],
          "| monotone:", out["checks"]["hand_submod_example"]["monotone"])
    print(" violation:", out["checks"]["hand_submod_example"]["violation"])
    print("== random graphs submodularity ==")
    rg = out["checks"]["random_graphs_submod"]
    print(f" tested {rg['tested']} graphs, with violation {rg['graphs_with_violation']} ({100*rg['fraction_with_violation']:.1f}%)")
    if rg["first_violation"]:
        fv = rg["first_violation"]
        print(" first violation n=", fv["n"], "delta=", fv["delta"], "min slack=", round(fv["min_submod_slack"], 3))
    print("== oracle counterexample ==")
    for k, v in out["checks"]["oracle_counterexample"].items():
        print(f" {k}: oracle_F={v['oracle_F']:.3f} (mask {v['oracle_mask']}) vs best_F={v['best_F']:.3f} (mask {v['best_mask']})")
    print(" random 4-node search:", out["checks"]["random_oracle_suboptimal"])
    print("== densest k-subgraph reduction check ==")
    print(" ", out["checks"]["densest_k_subgraph_reduction"]["match"], "/", out["checks"]["densest_k_subgraph_reduction"]["tested"], "match")
    print("== triangle stats ==")
    for k, v in tri_stats.items():
        print(f" {k:<18} m={v['m']:4d} zero-tri={100*v['frac_edges_zero_triangles']:5.1f}% mean_tri={v['mean_triangles']:.2f} mean_bridge={v['mean_bridge']:.3f}")
    print("saved", path)


if __name__ == "__main__":
    main()
