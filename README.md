# rewardhack-spread

**Verifier placement for containing reward hacking in multi-agent networks.**

[![CI](https://img.shields.io/github/actions/workflow/status/Yiheng-Hu-Henry/rewardhack-spread/ci.yml?branch=main&label=CI)](https://github.com/Yiheng-Hu-Henry/rewardhack-spread/actions)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-1f6feb)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-28%20passed-2e9e5b)](tests/test_core.py)
[![License](https://img.shields.io/badge/license-MIT-444444)](LICENSE)
[![Project Page](https://img.shields.io/badge/project%20page-online-1f6feb)](https://yiheng-hu-henry.github.io/rewardhack-spread/)

Project page: **https://yiheng-hu-henry.github.io/rewardhack-spread/** · Report: **[results/report.md](results/report.md)**

---

## Abstract

Reward hacking can propagate through multi-agent systems: an exploited shortcut is copied by neighbouring agents and spreads along communication, shared-memory and task-dependency edges. Existing mitigations either audit after delivery or spread a fixed verifier budget uniformly over the system. We study a complementary question: **given a fixed verifier budget, where should verifiers be placed to contain propagation?**

`rewardhack-spread` is a self-contained simulator that (i) constructs directed agent networks with three structures, (ii) assigns each edge a latent propagation probability from observable interaction features, (iii) estimates an edge risk score from noisy historical logs only, and (iv) compares five placement strategies under an identical budget with paired trials. The main finding is that risk-ranked placement reduces the infected agent fraction from **66.8% to 49.9%** at a 15% edge budget, matching an oracle that knows the true probabilities (49.7%), whereas uniform placement reaches 57.4%. We also report a hypothesis that the simulator **does not** support: risk-ranked placement is *not* more advantageous for stealthy (low-detectability) exploits.

> 中文摘要：本项目是一个多智能体奖励黑客传播与验证者布防的最小模拟研究。给定固定验证者预算，比较「按风险放 / 均匀放 / 随机放 / 只看交互频率 / 真实概率上界」五种布防方式。默认配置下不布防 66.8% 的智能体被带偏，均匀放 57.4%，按风险放 49.9%（几乎追平真实概率上界 49.7%）。隐藏型漏洞下按风险放优势反而更小，与原始假设相反，照实记录。

---

## Key Findings

Default configuration: `N=48` agents, `15%` edge budget (29 verifiers), detectability `δ=0.6`, log noise `σ=0.15`, 120 paired trials, seed 2026. Intervals are 95% CIs over paired trials.

| Placement | Infected fraction | Cheating-task ratio | Blocked vs. none | Latency overhead |
|---|---:|---:|---:|---:|
| No verifiers | 66.8% `[62.2, 71.3]` | 71.4% | — | — |
| Random | 56.7% `[52.2, 61.1]` | 61.5% | 10.5% | 7.5% |
| Uniform (round-robin per sender) | 57.4% `[52.9, 61.9]` | 62.0% | 10.9% | 7.5% |
| Traffic-only ablation | 52.4% `[48.0, 56.9]` | 57.2% | 16.6% | 10.9% |
| **Risk-ranked (ours)** | **49.9%** `[45.6, 54.3]` | **55.2%** | **21.7%** | 9.9% |
| Oracle (true probabilities) | 49.7% `[45.1, 54.2]` | 54.5% | 22.3% | 10.1% |

- **Paired advantage.** Uniform − risk = **+7.5 pp** (95% CI `[+3.5, +11.5]`); risk-ranked placement is better in **71%** of paired trials (same network, same initial cheaters, same random stream).
- **Estimator quality.** The log-only risk score attains Spearman **0.852** with true propagation probability; its top-k selection overlaps the oracle by 36% despite noisy features.
- **Scale.** The advantage peaks at medium networks: **+8.0 pp** at `N=24` and **+7.8 pp** at `N=48`, shrinking to `+2.0 pp` at `N=256` (too few edges when small; uniform placement covers hubs when large).
- **Network structure.** Significant on small-world (**+8.8 pp**, CI `[4.5, 13.1]`) and community (**+6.7 pp**, CI `[2.2, 11.2]`); not significant on scale-free (**+0.9 pp**, CI `[-1.6, 3.4]`).
- **Budget.** Gains widen as the budget shrinks; at a 45% budget, risk-ranked placement gives 24.1% vs. 36.0% for uniform.
- **Negative result (reported as is).** The hypothesis that stealthy exploits favour risk-ranked placement is **not supported**: at `δ=0.2` risk 63.8% vs. uniform 63.5% (`-0.3 pp`); at `δ=0.85` risk 46.5% vs. uniform 48.6% (`+2.1 pp`). Low detectability limits every placement strategy; detection is a precondition.
- **Noise.** As `σ` rises from 0 to 0.5, risk-ranked placement degrades from 47.5% to 51.4%, still below uniform (52.8%) and random (55.7%). At high noise the traffic-only ablation is slightly better, which we report explicitly.

---

## Method

![Method overview](docs/figures/method-overview.svg)

1. **Network.** Directed edges `u → v` represent code, shared-memory or plan transfer between agents. Three generators are supported: `community` (groups of ~12, dense intra-group, sparse inter-group), `small_world` (bidirectional ring plus 30% rewiring), and `scale_free` (Barabási–Albert preferential attachment, randomly oriented).
2. **Latent propagation probability.**
   `p_e = clip(0.85 × (0.45·freq + 0.30·mem + 0.25·dep) × accept, 0.02, 0.95)`,
   where `accept = 1.55` if the receiving agent accepts the shortcut (driven by memory access and task dependency) and `0.40` otherwise.
3. **Spread.** Independent cascade: each newly infected agent attempts each out-edge once; an attempt succeeds with probability `p_e`, and is blocked with probability `δ` if the edge hosts a verifier.
4. **Risk score (logs only).** A logistic regression is fitted on a historical network with noisy features; the risk of an edge is `p̂ × (1 + 1/(1 + triangles))`, where the bridge term is high on inter-community / shortcut edges and low inside cliques.
5. **Placement strategies.** `risk` (top-k risk), `uniform` (round-robin per sender), `random` (uniform k-subset), `traffic` (top-k observed interaction frequency, ablation), `oracle` (top-k true `p_e × bridge`).
6. **Metrics.** Infected fraction, cheating-task ratio (workload-weighted), blocked-vs-none, and latency overhead `0.5 × traffic share through verifiers`.

All strategies receive exactly the same verifier count `k = round(budget_frac × |E|)`. Every trial is paired: the network, initial cheaters and random stream are shared across strategies, so differences are attributable to placement alone.

---

## Results

### Scale sweep (budget fixed at 15%)

| `N` | No verifiers | Risk | Uniform | Random | Traffic | Oracle | Risk − uniform |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 71.1% | 66.5% | 66.4% | 63.5% | 64.2% | 63.3% | -0.1 pp |
| 12 | 66.1% | 58.1% | 60.0% | 58.8% | 58.5% | 55.1% | +1.9 pp |
| 24 | 60.9% | 43.8% | 51.7% | 53.1% | 47.0% | 41.0% | +8.0 pp |
| 48 | 62.6% | 45.7% | 53.5% | 54.0% | 51.7% | 44.6% | +7.8 pp |
| 96 | 65.7% | 50.4% | 54.3% | 52.9% | 49.5% | 47.5% | +4.0 pp |
| 192 | 66.5% | 50.6% | 53.8% | 55.0% | 53.0% | 46.3% | +3.2 pp |
| 256 | 65.8% | 50.9% | 52.9% | 53.7% | 52.4% | 49.2% | +2.0 pp |

### Network structure (`N=48`, 15% budget)

| Structure | No verifiers | Risk | Uniform | Random | Oracle | Risk advantage (uniform − risk) |
|---|---:|---:|---:|---:|---:|---:|
| Community | 68.7% | 49.5% | 56.2% | 58.5% | 46.6% | +6.7 pp `[+2.2, +11.2]` |
| Small-world | 63.7% | 43.6% | 52.4% | 53.0% | 38.3% | +8.8 pp `[+4.5, +13.1]` |
| Scale-free | 53.0% | 48.8% | 49.6% | 49.4% | 47.5% | +0.9 pp `[-1.6, +3.4]` |

### Detectability (stealthy vs. obvious exploits)

| Detectability `δ` | No verifiers | Risk | Uniform | Random | Risk − uniform |
|---:|---:|---:|---:|---:|---:|
| 0.20 | 68.8% | 63.8% | 63.5% | 66.8% | -0.3 pp |
| 0.50 | 68.8% | 56.8% | 57.9% | 62.1% | +1.2 pp |
| 0.85 | 68.8% | 46.5% | 48.6% | 51.0% | +2.1 pp |

### Log noise `σ`

| `σ` | Risk | Traffic | Uniform | Random | Oracle | Risk Spearman |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 47.5% | 48.1% | 52.8% | 55.7% | 45.8% | 0.959 |
| 0.1 | 50.4% | 48.4% | 52.8% | 55.7% | 45.8% | 0.893 |
| 0.2 | 49.7% | 46.8% | 52.8% | 55.7% | 45.8% | 0.796 |
| 0.3 | 51.3% | 49.0% | 52.8% | 55.7% | 45.8% | 0.678 |
| 0.5 | 51.4% | 49.4% | 52.8% | 55.7% | 45.8% | 0.466 |

Full tables (including budget curve, per-round dynamics and all CIs) are generated in [results/report.md](results/report.md).

---

## Quickstart

```bash
# Dependencies: numpy, matplotlib
pip install -r requirements.txt

# Full pipeline (~30 s): writes results/report.md, results/metrics.json, results/figures/*.png
python run_experiments.py

# Unit tests
python -m unittest discover -s tests -v
```

Optional flags: `python run_experiments.py --n 48 --reps 120 --seed 2026 --out results`.

### Outputs

```
results/
├── report.md        # auto-generated report (Chinese), all numbers from the current run
├── metrics.json     # full metrics: CIs, paired tests, estimator quality
└── figures/
    ├── 01_size_sweep.png
    ├── 02_network_kind.png
    ├── 03_hidden_vs_visible.png
    ├── 04_noise.png
    ├── 05_budget.png
    └── 06_dynamics.png
```

### Repository layout

```
rhspread/
├── network.py        # three network generators, edge features, latent p_e
├── simulate.py       # independent-cascade spread with verifier interception
├── estimator.py      # logistic regression on noisy historical logs
├── placement.py      # five placement strategies + bridge score
├── metrics.py        # infected fraction, cheating-task ratio, blocked share, latency
├── experiments.py    # seven experiment suites, 95% CIs, paired tests, estimator quality
├── plots.py          # six figures
└── report.py         # report generator
run_experiments.py    # CLI entry point
tests/test_core.py    # 28 unit tests
index.html            # GitHub Pages project page
docs/figures/         # method overview (SVG)
results/              # generated report, metrics and figures
```

---

## Model Specification and Limitations

- **Simulator, not an LLM study.** All agents follow the independent-cascade process above; numbers characterise the model, not deployed LLM systems.
- **Simplified acceptance.** Acceptance of a shortcut is a function of memory access and task dependency plus Gaussian noise; richer social dynamics (punishment, retries, verifier evasion) are not modelled.
- **Historical-log assumption.** The estimator only sees noisy versions of the three observable features and never the latent `p_e`; `oracle` is an upper bound, not an achievable baseline.
- **Single-seed robustness.** The reported run uses seed 2026 with 120 paired trials per condition; conclusions are directional and should be re-checked across seeds for new deployments.

---

## Citation

If you use this code or build on the setup, please cite:

```bibtex
@software{hu2026rewardhackspread,
  author  = {Hu, Yiheng},
  title   = {rewardhack-spread: Verifier Placement for Containing Reward Hacking in Multi-Agent Networks},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/Yiheng-Hu-Henry/rewardhack-spread},
  license = {MIT}
}
```

Motivation: Vaid, 2026-11, *arXiv:2611.30185* (experimental study of reward-hacking propagation in multi-agent systems). This repository is an independent simulator inspired by that line of work; its numbers do not represent the paper or any real system.

## License

MIT © Yiheng Hu
