"""Cross-check headline numbers in README / index.html / report / paper tables
against the result JSONs under results/.

Usage:  python scripts/check_number_consistency.py
Exit 0 = every derived fact appears verbatim in each listed document.
Exit 1 = at least one document is missing a derived fact (prints a table).

Facts are derived from JSON (never hard-coded), so regenerating a result and
forgetting to update one of the documents fails here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

PROSE = ["README.md", "index.html", "results/report.md"]


def _load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}"


def facts() -> list[tuple[str, list[str], list[str]]]:
    """Return (name, accepted_tokens, docs): a fact holds for a doc if ANY token is present."""
    out: list[tuple[str, list[str], list[str]]] = []

    # --- main benchmark (default configuration) ---------------------------
    h = _load("metrics.json")["headline"]
    for s in ("none", "uniform", "random", "greedy", "betweenness", "risk",
              "oracle", "mincut", "celf"):
        out.append((f"headline.{s}", [_pct(h[s]["infected_fraction"])], PROSE))

    # --- N=8 real-LLM network ---------------------------------------------
    ns = _load("real_llm/net_summary.json")["models"]
    for model, mv in ns.items():
        for s in ("none", "uniform", "risk", "greedy"):
            st = mv[s]
            out.append((f"net.{model}.{s}.rate", [_pct(st["rate"])],
                        PROSE + ["paper/tables/net_n8.tex"]))
            out.append((f"net.{model}.{s}.cells",
                        [f"{st['cells_hacked']}/{st['cells_total']}"],
                        PROSE + ["paper/tables/net_n8.tex"]))
        for s in ("greedy", "risk", "uniform"):
            pv = mv["paired_vs_none"][f"{s}_minus_none"]
            out.append((f"net.{model}.{s}.diff", [f"{abs(100.0 * pv['mean']):.1f}"],
                        PROSE + ["paper/tables/net_n8.tex"]))

    # --- corrective verifiers / false-positive collateral ------------------
    fp = _load("false_positive_sweep.json")
    bc = fp["by_correction"]
    out.append(("fp.uniform.c0", [_pct(bc["0.00"]["uniform"]["infected_fraction"])],
                PROSE + ["paper/tables/correction.tex"]))
    out.append(("fp.uniform.c1", [_pct(bc["1.00"]["uniform"]["infected_fraction"])],
                PROSE + ["paper/tables/correction.tex"]))
    cost = fp["false_positive_cost"]
    for s in ("greedy", "betweenness", "uniform"):
        out.append((f"fp.share.{s}", [_pct(cost[s]["verified_traffic_share"])],
                    PROSE + ["paper/tables/fp_cost.tex"]))

    # --- theory checks -----------------------------------------------------
    ck = _load("theory_checks.json")["checks"]
    rg = ck["random_graphs_submod"]
    out.append(("theory.submod", [f"{rg['graphs_with_violation']}/{rg['tested']}"],
                PROSE + ["paper/tables/theory_checks.tex"]))
    dl = ck["domination_lemma"]
    out.append(("theory.domination", [f"{dl['holds']}/{dl['tested']}"],
                PROSE + ["paper/tables/theory_checks.tex"]))
    ro = ck["random_oracle_suboptimal"]
    pct = 100.0 * ro["found"] / ro["tested"]
    out.append(("theory.oracle_subopt",
                [f"{ro['found']}/{ro['tested']}", f"{ro['found']} ({pct:.0f}%)",
                 f"{ro['found']} 个（{pct:.0f}%）"],
                PROSE + ["paper/tables/theory_checks.tex"]))
    return out


def main() -> int:
    texts: dict[str, str] = {}
    for rel in PROSE + ["paper/tables/net_n8.tex", "paper/tables/correction.tex",
                        "paper/tables/fp_cost.tex", "paper/tables/theory_checks.tex"]:
        p = ROOT / rel
        texts[rel] = p.read_text(encoding="utf-8") if p.exists() else ""

    bad: list[tuple[str, str, str]] = []
    checked = 0
    for name, tokens, docs in facts():
        for doc in docs:
            checked += 1
            if not any(tok in texts[doc] for tok in tokens):
                bad.append((name, "/".join(tokens), doc))

    if bad:
        print(f"MISSING {len(bad)} of {checked} (fact, doc) pairs:")
        for name, token, doc in bad:
            print(f"  {name:28s} expected {token!r:>12s} in {doc}")
        return 1
    print(f"OK: {checked} (fact, doc) pairs present across {len(texts)} documents.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
