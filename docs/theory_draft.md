# Theory draft — budgeted edge-level verifier placement (BEVP)

Status: v2 (2026-12-31). Propositions 1–4 are settled and verified by exhaustive enumeration on small
graphs (`scripts/theory_checks.py` → `results/theory_checks.json`, report §14). Items marked
**[Henry: …]** still need the author's hand: paper-style proofs, positioning against the literature,
and a final wording check.

## 1. Model

- Directed graph $G=(V,E)$, $|V|=n$, $|E|=m$; initial cheater set $S_0\neq\emptyset$ (in the simulator
  drawn uniformly at random, unknown to the defender; the theorems only need $S_0=\{s\}$, which is a
  permitted instance of the general problem).
- Edge transmission probability $p_e\in(0,1]$ (latent; estimated as $\hat p_e$ from noisy logs).
- Verifier detection probability $\delta\in(0,1]$; a verifier set $X\subseteq E$, $|X|=k$, changes the
  effective transmission probability to
  $$q_e(X)=p_e\,(1-\delta\,\mathbf 1[e\in X]).$$
- Independent cascade: each newly infected $u$ attempts each out-edge $(u,v)$ once; $v$ is infected with
  probability $q_{uv}(X)$. Let $\mathrm{Inf}(S_0;q(X))\subseteq V$ be the final infected set.
- Objective: $F(X)=\mathbb E\big[\,|\mathrm{Inf}(S_0;q(X))|\,\big]/n$, minimise over $|X|=k$.

Comparison objects: $\mathrm{OPT}_k=\min_{|X|=k}F(X)$; the static **oracle** top-$k$ edges by
$p_e(1+\text{bridge}_e)$ with $\text{bridge}_e=1/(1+\text{tri}_e)$; and **greedy flow** (top-$k$ by
estimated expected successful transmissions).

## 2. Proposition 1 (NP-hardness) — settled

**Claim.** The decision version of BEVP — given $(G,p,\delta,k,B,S_0)$, does there exist
$X\subseteq E$, $|X|=k$ with $F(X)\le B$? — is NP-hard, even in the deterministic special case
$p_e\equiv 1$, $\delta=1$, $S_0=\{s\}$.

**Reduction from Densest k-Subgraph (DkS).** Given an undirected graph $H=(V_H,E_H)$ and integers
$k,T$: is there $S\subseteq V_H$, $|S|=k$, inducing at least $T$ edges? (DkS is NP-hard.)

Build a directed graph $G$:
- nodes: source $s$; a set node $x_i$ for each $i\in V_H$; an element node $y_e$ for each $e\in E_H$;
- edges: $s\to x_i$ for every $i$; and for each $e=\{i,j\}\in E_H$, edges $x_i\to y_e$ and $x_j\to y_e$
  (so each element has in-degree exactly 2: $x_i$ and $x_j$);
- $p_e\equiv 1$, $\delta=1$, $S_0=\{s\}$, budget $k$ (take $k\le |V_H|$).

With $p=1$, $\delta=1$, blocking an edge deletes it and the infected set is the set reachable from $s$.

*Upper bound (a set-edge solution exists for every S).* Blocking $X_S=\{s\to x_i : i\in S\}$ gives
$$\mathrm{Inf}(X_S)=\{s\}\cup\{x_i: i\notin S\}\cup\{y_e:\ e\text{ has at least one endpoint outside }S\},$$
so
$$|\mathrm{Inf}(X_S)| = 1 + (|V_H|-k) + \big(|E_H| - e(S)\big),$$
where $e(S)$ is the number of edges of $H$ induced by $S$. Hence a solution with $|\mathrm{Inf}|\le 1+|V_H|-k+|E_H|-T$
exists iff DkS has a $k$-subset with $e(S)\ge T$.

*Why cross-edge blocking cannot improve the optimum (domination).* If $X$ blocks an edge $x_i\to y_e$, then
$y_e$ is saved only if **both** of its in-edges are blocked (if only one is blocked, the other endpoint
still reaches $y_e$); blocking a pair $x_i\to y_e$, $x_j\to y_e$ costs 2 and saves at most the single
node $y_e$ plus nothing else, whereas blocking $s\to x_i$ and $s\to x_j$ costs the same and saves
$x_i$, $x_j$ and every element reachable only through them. With $|X|=k\le |V_H|$ one can therefore
replace any cross-edge subset by unblocked set edges without increasing $|\mathrm{Inf}|$; an optimal
$X$ can be assumed to consist of set edges only. (Formal induction on the number of cross edges in $X$;
this is the step to write out carefully in the paper. **[Henry: verify and write in paper style]**.)

*Computational check.* On 12 random small instances (4–5 vertices, 2–4 edges, $k\in\{2,3\}$) we
enumerated every $k$-edge subset and every live-edge outcome: the brute-force optimum equals
$n-(k+\max_S e(S))$ in 24/24 cases.

*Remark on the seed.* The reduction fixes $S_0=\{s\}$. The simulator instead draws $S_0$ uniformly at
random; the fixed-seed problem is the special case of the general BEVP with a deterministic seed
distribution, so the theorem is a worst-case hardness statement for the same objective. **[Henry: keep
this sentence precise; do not claim hardness for every seed distribution.]**

## 3. Proposition 2 (monotonicity) — proved, checked

Under the natural coupling (same cascade coins), $X\subseteq Y\Rightarrow q_e(Y)\le q_e(X)$ for all
$e$, hence $\mathrm{Inf}(q(Y))\subseteq \mathrm{Inf}(q(X))$ and $F(Y)\le F(X)$. Adding verifiers never
hurts; $\mathrm{OPT}_k$ is non-increasing in $k$ (matches the budget sweep). Exact check: 0 violations
on 120 random small graphs.

## 4. Proposition 3 (static per-edge rankings, including the oracle, are not optimal) — settled

**Claim.** There exist $(G,p,\delta,S_0)$ and $k$ such that the static oracle top-$k$ set is strictly
worse than another $k$-subset, even with $S_0$ and $p$ known.

**Explicit counterexample (5 edges, 6 nodes, triangle-free, so every bridge weight equals 1).**
Edges: $s\to a$ with $p=0.95$ ($a$ has no out-edges); chain $s\to b\to c\to d\to e$ with
$p=0.8,\,0.95,\,0.95,\,0.95$. Oracle score $=2p_e$; top-1 is $s\to a$ ($1.90$ vs. $1.80$ on the chain).

| seed model | oracle top-1: $s\to a$ | blocking $s\to b$ | blocking $s\to a$ |
|---|---:|---:|---:|
| fixed seed $s$, $\delta=0.6$ | 4.348 | **3.137** | — |
| uniform random seed, $\delta=0.6$ | 2.477 | — | best is $3\to4$: **2.070** |

(The dead-end edge $s\to a$ has the largest single-edge probability, but blocking it saves at most one
node; blocking the chain root cuts a cascade of expected length $>1$.)

**More evidence.** On 300 random directed graphs with $n=4$, $m=4$, $k=1$, $\delta=0.6$, uniformly
random seeds, the oracle's top-1 edge is strictly suboptimal in **133/300 (44%)** of instances.

**Reading.** The oracle bounds the *proxy* $p_e(1+\text{bridge}_e)$, not the placement problem. This
explains the empirical ordering greedy flow (45.1%) < oracle (49.7%): the proxy scores edges in
isolation and ignores saturation/redundancy; expected-flow greedy estimates the global objective.

## 5. Proposition 4 (the objective is not submodular → no 1−1/e guarantee for CELF) — settled

**Claim.** $F$ is monotone non-increasing (Prop. 2) but **not** submodular on edge sets: there exist
$A,B\subseteq E$ with
$$F(A)+F(B) < F(A\cup B)+F(A\cap B),$$
so the decreasing marginal gains required by Nemhauser–Wolsey–Fisher do not hold.

**Explicit counterexample (3 edges).** $s\to a$ ($p=1$, edge $e_0$), $a\to b$ ($p=1$, $e_1$),
$s\to b$ ($p=0.5$, $e_2$); $\delta=1$; uniform random seed; expected infected agents:

| $X$ | $\emptyset$ | $\{e_0\}$ | $\{e_1\}$ | $\{e_0,e_1\}$ |
|---|---:|---:|---:|---:|
| $F(X)$ | 2.000 | 1.500 | 1.500 | 1.167 |

$F(\{e_0\})+F(\{e_1\})=3.000 < F(\{e_0,e_1\})+F(\emptyset)=3.167$: blocking both $s\to a$ and $a\to b$
removes $s$'s only route to $b$ altogether, so the second block is worth *more* once the first is in
place (complementarity, not diminishing returns). Exact check: **120/120** random small graphs
($n\in\{5,6\}$, $m\in\{6,7,8\}$, $\delta\in\{0.5,0.6,1\}$) contain at least one violating pair.

**Consequence.** CELF / lazy greedy on $F$ has no $(1-1/e)$ approximation guarantee in this model. We
therefore report CELF only as a strong heuristic baseline; its empirical result (50.1% vs. 45.1% for
expected-flow greedy) is consistent with the missing guarantee and is *not* a claim that exact greedy
would be optimal. **[Henry: check what Budak 2011 / Nguyen 2012 actually prove — their objective and
their blocking operation may differ from $q_e=p_e(1-\delta\mathbf 1[e\in X])$; reconcile in 2–3
sentences, do not claim their results are wrong.]**

## 6. Triangle lemma (conditional) and a correction to the scale-free story

**Lemma.** If $G$ has no triangles (underlying undirected graph), then $\text{tri}_e=0$ for every edge,
$\text{bridge}_e\equiv 1$, so $\text{risk}_e=2\hat p_e$ and the risk ranking equals the $\hat p_e$
ranking.

**Correction.** An earlier draft attributed the scale-free failure of the risk score to this lemma
("BA graphs have almost no triangles, bridge is ~constant"). That is **false for our own generator**:
the `scale_free` networks have 13.5% zero-triangle edges and 2.53 triangles per edge on average at
$N=48$ (and 42.1% / 1.32 at $N=192$). The empirical facts are: Spearman$(p,\text{risk})\approx
0.89\text{–}0.92$ on all three structures; on scale-free, risk is 48.8% vs. uniform 49.6% (n.s.) and
the true-probability oracle is 47.5% (also n.s. vs. uniform), while betweenness (46.6%) and greedy
(42.4%) still win. The correct explanation is that the static per-edge proxy $p_e(1+\text{bridge})$
ignores redundancy on hub-dominated graphs — not bridge degeneracy. README, report §7 and index.html
now say this; do not reintroduce the old sentence.

## 7. What remains for Henry

1. Rewrite Props. 1–4 in paper style (definitions, theorem statements, proofs); verify the domination
   step of Prop. 1 and the fixed-seed wording yourself.
2. Literature check on submodularity of influence blocking under Budak 2011 / Nguyen 2012 and write the
   reconciling paragraph (Prop. 4 is about *this* model's edge-level soft blocking).
3. Decide whether the conditional triangle lemma earns space in the paper; if kept, move it to the
   appendix.
4. Turn Prop. 3 + Prop. 4 into one short “why static proxies and CELF are heuristics” paragraph in the
   Discussion (the numbers already exist: oracle 49.7% vs. greedy 45.1%; CELF 50.1%).
5. Read the exact checks once (`python scripts/theory_checks.py`) so you can defend every number.
