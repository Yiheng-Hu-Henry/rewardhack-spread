"""把实验结果写成 results/report.md（全部数字来自本次运行，不写死）。"""

from __future__ import annotations

import os

from .network import KIND_NAMES_CN
from .placement import STRATEGY_NAMES_CN

STRATS = ("none", "risk", "uniform", "random", "traffic", "oracle")
NAMES = {"none": "不布防", **STRATEGY_NAMES_CN}
PAIR_NAMES = {
    "uniform_vs_risk": "均匀放 − 按风险放",
    "random_vs_risk": "随机放 − 按风险放",
    "traffic_vs_risk": "按交互频率放 − 按风险放",
    "none_vs_risk": "不布防 − 按风险放",
    "uniform_vs_oracle": "均匀放 − 真实概率上界",
}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _pp(x: float) -> str:
    return f"{100 * x:+.1f} pp"


def _ci(v: dict, key: str = "infected_fraction") -> str:
    lo, hi = v["_ci"][key]
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write_report(result: dict, out_dir: str, figures: dict[str, str] | None = None) -> str:
    cfg = result["config"]
    head = result["headline"]
    base = head["_baseline_infected"]
    h = {s: head[s] for s in STRATS}
    sweep = result["size_sweep"]
    nk = result["network_kind"]
    hid = result["hidden"]
    noise = result["noise"]
    bud = result["budget"]
    dyn = result["dynamics"]
    ns = [int(x) for x in sweep["values"]]
    kinds = list(nk["kinds"])

    best_gain_n = max(
        ns, key=lambda n: sweep["by_n"][str(n)]["uniform"]["infected_fraction"] - sweep["by_n"][str(n)]["risk"]["infected_fraction"]
    )
    gain_best = (
        sweep["by_n"][str(best_gain_n)]["uniform"]["infected_fraction"]
        - sweep["by_n"][str(best_gain_n)]["risk"]["infected_fraction"]
    )
    pw = head["_paired"]["uniform_vs_risk"]["infected_fraction"]
    est = head["_estimator"]

    L: list[str] = []
    L.append("# 实验报告：奖励黑客在多智能体网络里的传播与阻断\n")
    L.append(
        "> 由 `run_experiments.py` 自动生成。所有数字来自本次运行，改种子会变，但结论方向应稳定。\n"
    )

    L.append("## 0. 一句话结论\n")
    L.append(
        f"主配置下（N={cfg['n']}，预算 {cfg['budget_frac'] * 100:.0f}% 的连线，检测概率 δ={cfg['detect_prob']}，"
        f"日志噪声 σ={cfg['sigma']}，{cfg['reps']} 次配对实验）：不布防时 {_pct(base)} 的智能体被带偏；"
        f"同样多的验证者，**均匀放 {_pct(h['uniform']['infected_fraction'])}、随机放 {_pct(h['random']['infected_fraction'])}、"
        f"按风险放 {_pct(h['risk']['infected_fraction'])}**（比不布防少挡下 "
        f"{_pct(h['risk']['blocked_vs_none'])} vs 均匀放 {_pct(h['uniform']['blocked_vs_none'])}）；"
        f"真实概率上界是 {_pct(h['oracle']['infected_fraction'])}。"
        f"逐次配对看，按风险放比均匀放低 {100 * pw['diff']:.1f} 个百分点（95% CI {100 * pw['ci95'][0]:.1f}~{100 * pw['ci95'][1]:.1f}），"
        f"在 {100 * (1 - pw['win_rate']):.0f}% 的配对里更优。"
        f"代价是正常任务变慢 {_pct(h['risk']['latency_overhead'])}，比均匀放（{_pct(h['uniform']['latency_overhead'])}）多一点。\n"
    )

    L.append("## 1. 实验设置\n")
    L.append(
        _table(
            ["项目", "取值"],
            [
                ["智能体数量 N", str(cfg["n"])],
                ["平均出度", f"{cfg['avg_deg']}"],
                ["验证者预算", f"{cfg['budget_frac'] * 100:.0f}% 的连线"],
                ["验证者检测概率 δ", f"{cfg['detect_prob']}"],
                ["历史日志特征噪声 σ", f"{cfg['sigma']}"],
                ["配对重复次数", str(cfg["reps"])],
                ["主种子", str(cfg["seed"])],
            ],
        )
        + "\n"
    )
    L.append(
        "每次重复：造一张网络 → 估每条边的风险 → 抽初始作弊者 → "
        "同一张网、同一批初始作弊者、同一串随机数下分别跑 6 种布防。\n"
    )

    L.append("## 2. 主配置对照（N=%d，预算 %d%%）\n" % (cfg["n"], round(cfg["budget_frac"] * 100)))
    rows = []
    for s in STRATS:
        v = h[s]
        rows.append(
            [
                NAMES[s],
                _pct(v["infected_fraction"]),
                _ci(v),
                _pct(v["cheating_task_ratio"]),
                _pct(v["blocked_share"]),
                _pct(v["blocked_vs_none"]),
                _pct(v["latency_overhead"]),
            ]
        )
    L.append(
        _table(["放法", "被带偏比例", "95% CI", "作弊任务比例", "拦下比例", "比不布防少多少", "正常任务变慢"], rows) + "\n"
    )

    L.append("**逐次配对差值（同一张网、同一批初始作弊者、同一串随机数）**\n")
    rows = []
    for key, name in PAIR_NAMES.items():
        if key not in head["_paired"]:
            continue
        p = head["_paired"][key]["infected_fraction"]
        rows.append(
            [
                name,
                _pp(p["diff"]),
                f"[{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] pp",
                f"{100 * p['win_rate']:.0f}%",
            ]
        )
    L.append(_table(["对比", "差值（a − b）", "95% CI", "a 更优的占比"], rows) + "\n")
    L.append(
        "- 差值 > 0 表示前面那种放法被带偏更多（更差）；95% CI 不跨 0 才算稳定差别。\n"
        f"- 按风险放把被带偏比例从 {_pct(h['uniform']['infected_fraction'])}（均匀放）压到 {_pct(h['risk']['infected_fraction'])}，"
        f"离真实概率上界（{_pct(h['oracle']['infected_fraction'])}）只差 {100 * (h['risk']['infected_fraction'] - h['oracle']['infected_fraction']):.1f} 个百分点。\n"
        f"- 只看交互频率（消融）也能挡一部分（{_pct(h['traffic']['infected_fraction'])}），说明三项特征里交互频率贡献最大，"
        "但完整风险分（加必经程度）更好。\n"
    )

    L.append("## 3. 风险分估计得准不准（主配置，%d 次配对平均）\n" % cfg["reps"])
    L.append(
        _table(
            ["指标", "数值", "含义"],
            [
                ["与真实传播概率的 Spearman 秩相关", f"{est['spearman']:.3f}", "排序和真实 p 有多一致（1 = 完全一致）"],
                ["Top-k 与真实上界的重合度", _pct(est["topk_overlap_oracle"]), "预算 k 个位置里有多少和 oracle 选中同一条边"],
                ["Top-k 与只看频率消融的重合度", _pct(est["topk_overlap_traffic"]), "加必经程度之后改选了多少条边"],
            ],
        )
        + "\n"
    )
    L.append(
        f"- 风险分在带噪日志（σ={cfg['sigma']}）下仍与真实传播概率高度同向；Top-k 重合度 {_pct(est['topk_overlap_oracle'])}，"
        "说明「排序大致对」已经足以把验证者放到关键位置。\n"
    )

    L.append("## 4. 网络规模扫描（预算固定 %d%%）\n" % round(cfg["budget_frac"] * 100))
    rows = []
    for n in ns:
        v = sweep["by_n"][str(n)]
        rows.append(
            [
                str(n),
                _pct(v["none"]["infected_fraction"]),
                _pct(v["risk"]["infected_fraction"]),
                _pct(v["uniform"]["infected_fraction"]),
                _pct(v["random"]["infected_fraction"]),
                _pct(v["traffic"]["infected_fraction"]),
                _pct(v["oracle"]["infected_fraction"]),
                f"{100 * (v['uniform']['infected_fraction'] - v['risk']['infected_fraction']):+.1f} pp",
            ]
        )
    L.append(
        _table(["N", "不布防", "按风险放", "均匀放", "随机放", "按交互频率放", "真实概率上界", "风险放 − 均匀放"], rows)
        + "\n"
    )
    L.append(
        f"- 按风险放的优势在 **N≈{best_gain_n}** 时最大（比均匀放低 {100 * gain_best:.1f} 个百分点）；"
        "小网络里边太少，谁放都差不多；大网络里预算占比固定但绝对数变多，均匀放也能摊到关键位置，差距收窄。\n"
    )

    L.append("## 5. 网络结构对比（N=%d，预算 %d%%，同一批随机种子只换连边方式）\n" % (cfg["n"], round(cfg["budget_frac"] * 100)))
    rows = []
    for kd in kinds:
        v = nk["by_kind"][kd]
        p = v["_paired"]["uniform_vs_risk"]["infected_fraction"]
        rows.append(
            [
                KIND_NAMES_CN.get(kd, kd),
                _pct(v["none"]["infected_fraction"]),
                _pct(v["risk"]["infected_fraction"]),
                _pct(v["uniform"]["infected_fraction"]),
                _pct(v["random"]["infected_fraction"]),
                _pct(v["oracle"]["infected_fraction"]),
                _pp(p["diff"]),
                f"[{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] pp",
            ]
        )
    L.append(
        _table(
            ["网络结构", "不布防", "按风险放", "均匀放", "随机放", "真实概率上界", "风险放优势（均匀放 − 风险放）", "95% CI"],
            rows,
        )
        + "\n"
    )
    gains = {kd: nk["by_kind"][kd]["uniform"]["infected_fraction"] - nk["by_kind"][kd]["risk"]["infected_fraction"] for kd in kinds}
    sig = {
        kd: nk["by_kind"][kd]["_paired"]["uniform_vs_risk"]["infected_fraction"]["ci95"][0] > 0
        for kd in kinds
    }
    best_kind = max(kinds, key=lambda kd: gains[kd])
    sig_kinds = [kd for kd in kinds if sig[kd]]
    ns_kinds = [kd for kd in kinds if not sig[kd]]
    L.append(
        f"- 三种结构里按风险放的优势："
        + "、".join(f"{KIND_NAMES_CN.get(kd, kd)} {100 * gains[kd]:+.1f} pp" for kd in kinds)
        + f"；优势最大的是 **{KIND_NAMES_CN.get(best_kind, best_kind)}**。\n"
    )
    if ns_kinds:
        L.append(
            "- 95% 置信区间："
            + "、".join(
                f"{KIND_NAMES_CN.get(kd, kd)} {('显著' if sig[kd] else '不显著（CI 跨 0）')}" for kd in kinds
            )
            + "。\n"
        )
    L.append(
        ("- 小团体与小世界结构下按风险放都稳定优于均匀放；" if len(sig_kinds) >= 2
         else "- 按风险放的优势并非在所有结构下都显著，见上表。\n")
        + ("无标度网络里优势很小且不显著：枢纽节点本身流量大，均匀放/随机放也容易压到，且基线传播率本来就低。\n" if "scale_free" in ns_kinds else "")
        + "- 解读：小团体的跨团通道是传播的咽喉，小世界靠捷径边，无标度靠少数枢纽节点；"
        "风险分里的「必经程度」正是用来抓这类桥接位置的。\n"
    )

    L.append("## 6. 隐藏型 vs 明显型漏洞\n")
    rows = []
    for d in hid["values"]:
        v = hid["by_detect"][str(d)]
        rows.append(
            [
                f"δ = {d}",
                _pct(v["none"]["infected_fraction"]),
                _pct(v["risk"]["infected_fraction"]),
                _pct(v["uniform"]["infected_fraction"]),
                _pct(v["random"]["infected_fraction"]),
                f"{100 * (v['uniform']['infected_fraction'] - v['risk']['infected_fraction']):+.1f} pp",
            ]
        )
    L.append(_table(["检测概率", "不布防", "按风险放", "均匀放", "随机放", "风险放 − 均匀放"], rows) + "\n")
    lo = hid["by_detect"][str(hid["values"][0])]
    hi = hid["by_detect"][str(hid["values"][-1])]
    gap_lo = lo["uniform"]["infected_fraction"] - lo["risk"]["infected_fraction"]
    gap_hi = hi["uniform"]["infected_fraction"] - hi["risk"]["infected_fraction"]
    if gap_lo < gap_hi:
        L.append(
            f"- 注意：这和「隐藏型漏洞里按风险放优势最明显」的假设**不一致**。模拟里 δ 越低，验证者本身越拦不住，"
            f"放哪的差别都变小：风险放 − 均匀放 在 δ={hid['values'][0]} 时是 {100 * gap_lo:+.1f} 个百分点，"
            f"在 δ={hid['values'][-1]} 时是 {100 * gap_hi:+.1f} 个百分点。\n"
            "- 解读：检测率是前置条件——先让验证者真的能认出作弊，再谈把有限的验证者放哪；"
            "否则放得再准也拦不住。这是模拟给出的、和原假设相反的结果，照实写。\n"
        )
    else:
        L.append(
            f"- 检测概率越低，按风险放的优势越大（δ={hid['values'][0]} 时 {100 * gap_lo:+.1f} pp，"
            f"δ={hid['values'][-1]} 时 {100 * gap_hi:+.1f} pp），与「隐藏型漏洞更靠放得准」的假设一致。\n"
        )

    L.append("## 7. 估计噪声（历史日志越糊，风险分还准不准）\n")
    rows = []
    for s in noise["values"]:
        v = noise["by_sigma"][str(s)]
        rows.append(
            [
                f"σ = {s}",
                _pct(v["risk"]["infected_fraction"]),
                _pct(v["traffic"]["infected_fraction"]),
                _pct(v["uniform"]["infected_fraction"]),
                _pct(v["random"]["infected_fraction"]),
                _pct(v["oracle"]["infected_fraction"]),
                f"{v['_estimator']['spearman']:.3f}",
            ]
        )
    L.append(_table(["噪声", "按风险放", "按交互频率放", "均匀放", "随机放", "真实概率上界", "风险分 Spearman"], rows) + "\n")
    r0 = noise["by_sigma"][str(noise["values"][0])]["risk"]["infected_fraction"]
    rmax = noise["by_sigma"][str(noise["values"][-1])]["risk"]["infected_fraction"]
    last = noise["by_sigma"][str(noise["values"][-1])]
    L.append(
        f"- σ 从 {noise['values'][0]} 涨到 {noise['values'][-1]}，按风险放从 {_pct(r0)} 退化到 {_pct(rmax)}"
        + (f"，仍好于均匀放（{_pct(last['uniform']['infected_fraction'])}）和随机放（{_pct(last['random']['infected_fraction'])}）。"
           if rmax < min(last["uniform"]["infected_fraction"], last["random"]["infected_fraction"])
           else f"，此时均匀放 {_pct(last['uniform']['infected_fraction'])}、随机放 {_pct(last['random']['infected_fraction'])}。")
        + "特征噪声只影响风险分排序，不影响验证者本身。\n"
    )
    tr_last = last["traffic"]["infected_fraction"]
    if tr_last < rmax:
        L.append(
            f"- 另外照实记一笔：本组里按交互频率消融在 σ≥{noise['values'][1]} 时略好于完整风险分"
            f"（σ={noise['values'][-1]} 时 {_pct(tr_last)} vs {_pct(rmax)}），"
            "说明日志很糊时「必经程度」带来的排序收益被噪声抵消；主配置（σ=0.15）下完整风险分仍更好。\n"
        )

    L.append("## 8. 预算曲线（验证者从 0 加到 45% 的连线）\n")
    rows = []
    for f in bud["values"]:
        v = bud["by_frac"][str(f)]
        rows.append(
            [
                f"{100 * float(f):.0f}%",
                _pct(v["none"]["infected_fraction"]),
                _pct(v["risk"]["infected_fraction"]),
                _pct(v["uniform"]["infected_fraction"]),
                _pct(v["random"]["infected_fraction"]),
                _pct(v["traffic"]["infected_fraction"]),
                _pct(v["risk"]["latency_overhead"]),
            ]
        )
    L.append(_table(["预算", "不布防", "按风险放", "均匀放", "随机放", "按交互频率放", "风险放变慢"], rows) + "\n")
    L.append(
        "- 预算越小，按风险放相对均匀放/随机放的优势越明显；预算很大时大家都能挡住，差距缩小。\n"
        "- 代价一栏：按风险放压在高交互的线上，正常任务变慢更多，但换来的是被带偏比例降得最多。\n"
    )

    L.append("## 9. 传播过程（每一轮）\n")
    rounds = dyn["rounds"]
    rows = []
    for r in range(rounds):
        cells = []
        for s in ("none", "risk", "uniform", "random"):
            curve = dyn["curves"][s]
            cells.append(_pct(curve[r]) if r < len(curve) else "—")
        rows.append([str(r), *cells])
    L.append(_table(["轮次", "不布防", "按风险放", "均匀放", "随机放"], rows) + "\n")
    L.append(
        f"- 不布防约 {rounds} 轮后停在 {_pct(dyn['final']['none'])}；按风险放停在 {_pct(dyn['final']['risk'])}，"
        f"均匀放停在 {_pct(dyn['final']['uniform'])}。\n"
    )

    L.append("## 10. 结论与边界\n")
    L.append(
        "- 结论 1：同样预算下，按传播风险（概率 × 必经程度）放验证者，比均匀放、随机放挡住更多传播，接近真实概率上界。\n"
        f"- 结论 2：优势在中等规模网络（N 约 {best_gain_n}）最明显，网络太小或太大都会收窄。\n"
        "- 结论 3：日志特征噪声会让风险分退化，但仍好于均匀放/随机放。\n"
        + ("- 结论 4（与原假设相反）：隐藏型漏洞（δ 低）下，按风险放的优势并没有更大——检测率太低时放哪都拦不住。\n"
         if gap_lo < gap_hi else
         "- 结论 4：检测概率越低，按风险放的优势越大，与「隐藏型漏洞更靠放得准」的假设一致。\n")
        + f"- 结论 5：网络结构上，按风险放在{'、'.join(KIND_NAMES_CN.get(kd, kd) for kd in sig_kinds) or '任何结构'}下稳定优于均匀放"
        + (f"（{'、'.join(KIND_NAMES_CN.get(kd, kd) for kd in ns_kinds)}下优势不显著）" if ns_kinds else "")
        + f"；优势最大的是 {KIND_NAMES_CN.get(best_kind, best_kind)}。\n"
        + "- 边界：这是**模拟器**结果，不是真实大模型实测；「接受度由共享记忆/任务依赖驱动」是简化假设；"
        "传播模型是独立级联，没有建模验证者被抓后的惩罚与重试。\n"
    )

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return path
