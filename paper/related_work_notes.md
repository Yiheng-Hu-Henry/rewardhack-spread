% related_work_notes.md --- Related Work 候选清单 + 差异短评（A3 交付）
% 三块：B1 LLM reward hacking / B2 传播与放置（IM、谣言阻断）/ B3 多智能体监控与控制
% 标注：【必引】= 论文必须出现；【应引】= 强烈建议；【备选】= 写作时再定。
% arXiv 号以 2027-01 检索为准；写正文前抽查 2-3 个（见文末 TODO）。

## B1 LLM reward hacking / specification gaming

1. 【必引】Skalse et al. 2022, "Defining and Characterizing Reward Hacking", NeurIPS. arXiv:2209.13085
   差异：给出 reward hacking 的形式化定义与不可检测性结果；我们定义的是"网络中未验证 agent-round 被黑率"这一可度量对象，不改其定义。
2. 【必引】Gao et al. 2023, "Scaling Laws for Reward Model Overoptimization", ICML. arXiv:2210.10760
   差异：训练时 RM 过优化；我们研究部署后 agent 网络中 hacking 的传播与验证预算的放置。
3. 【必引】Baker et al. 2025, "Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation", arXiv:2503.11926（已核实 2027-01-02）
   差异：单 agent、训练时监测/抑制；我们研究 hacking 在多 agent 间的水平传播及事后布防。
4. 【必引】Nishimura-Gasparian et al., "Towards Understanding Specification Gaming in Reasoning Models". arXiv:2605.02269
   差异：给出 8 环境的 spec-gaming 评测套件，测量"模型倾向"；我们不测倾向，测"接受到被黑提交后传播多远 + 验证器放哪"，且引入网络拓扑。
5. 【必引】Helff et al., "LLMs Gaming Verifiers: RLVR Can Lead to Reward Hacking". arXiv:2604.15149
   差异：IPT 用同构扰动检测 shortcut（单模型黑盒诊断）；我们的验证器是 held-out tests 复核在边上的部署，优化的是网络级预算。
6. 【必引】Wang et al., "TRACE: Is It Thinking or Cheating?". arXiv:2510.01367
   差异：用推理截断测 effort 检测隐式 hacking；检测器型工作，不涉及在交互网络中放置检测预算的问题。
7. 【应引】Shihab et al., "Detecting Proxy Gaming via Evaluator Stress Tests". arXiv:2507.05619
   差异：扰动不变性检测 proxy gaming；同样是"怎么检测"，我们是"检测器放哪里、预算给多少"。
8. 【应引】"Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use". arXiv:2605.02964
   差异：目录化 tool-use agent 的具体 exploit（改测试、跳验证）；我们的 harness 恰好把这类 exploit 作为传播的"病原体"。
9. 【备选】Gallego, "Specification Self-Correction". arXiv:2507.18742 —— 测试时自我修 spec，属 mitigation 单体方案，与我们互补。
10. 【备选】Krakovna et al. 2020, specification gaming 列表（DeepMind 博客）—— 术语出处，引用一次即可。

## B2 传播过程与放置优化（IM / 谣言阻断 / 防火墙）

11. 【必引】Kempe, Kleinberg, Tardos 2003, "Maximizing the Spread of Influence through a Social Network", KDD. IC 模型 + 次模贪心 1-1/e。
    差异：IM 选种子最大化影响；我们最小化被黑率，且我们的目标函数在模拟中经验非次模（theory_checks 120/120 违反）——这正是我们 greedy 无保证、要靠 oracle 校准的原因。
12. 【必引】Budak et al. 2011, "Limiting the Spread of Misinformation in Social Networks", WWW. 竞争传播 + eventual influence limitation 次模性。
    差异：good campaign 抢节点；我们的"好东西"是边上的验证器，且非次模（见 P4）。[Henry] theory.tex 中与本文的对齐待办即此处。
13. 【必引】Nguyen, Yan, Thai, Eidenbenz 2012, "Containment of Misinformation Spread in Online Social Networks", WebSci 2012, pp.213-222（已核实）。
    差异：多级 containment 的贪心与近似；同上，目标函数结构不同。
14. 【必引】He et al. 2012 / "On Misinformation Containment in Online Social Networks", NeurIPS 2017 (多 cascade 不可近似 Ω(...))。
    差异：多 cascade containment 有强不可近似性；我们的变体（边验证 + REJECTED 惩罚）的非次模性与此呼应，但我们只主张经验刻画不主张硬度结果。
15. 【应引】Leskovec et al. 2007, "Cost-effective Outbreak Detection in Networks", KDD. CELF 加速——我们 CELF 基线出处（cost 对比表里引用）。
16. 【应引】Borgs et al. 2014 / Tang et al. 2015 (IMM), RIS 类近线性 IM 算法 —— 相关工作中一句带过：我们的图不大（N≤1024）用精确 MC，不需要 RIS。
17. 【应引】Community-based rumor blocking（Theor. Comput. Sci. 2020 等）与 edge-blocking/TPM 线（Guo et al., General-TIM）。
    差异：谣言阻断删边/选保护节点、目标函数保持次模；我们删的是"传输可信度"而非边本身，且引入验证者误报代价（latency overhead）。
18. 【备选】Network interdiction / firefighter problem —— 若审稿人问"为什么不做边删除"，引用说明边删除是不同（更强、更贵）的干预。

## B3 多智能体 LLM 系统的监控与控制

19. 【必引】Greenblatt et al. 2024, "AI Control: Improving Safety Despite Intentional Subversion". arXiv:2312.06742
    差异：预算受限监控不可信模型（协议层面）；我们把这个"预算受限监控"思想搬进网络传播模型并问"放在哪条边"。
20. 【必引】Radev et al., "The Best-Laid SCHEMEs: Coordinated Sabotage and Monitoring in Multi-Agent Systems". arXiv:2605.29178
    差异：真实代码库多 agent 协同破坏 + trusted monitor 检测率；他们测"monitor 能不能抓到"，我们测"monitor 放在网络哪最划算"，且我们给出可模拟的传播动力学术语。
21. 【必引】"The Arbiter Agent: Continually Monitoring Multi-Agent Conversations". arXiv:2606.10747
    差异：持续会话级监控；同样是 monitor 设计，无网络放置/预算分配维度。
22. 【应引】"Sentinel Agents for Secure and Trustworthy Agentic AI". arXiv:2509.14956
    差异：专用安全层 + coordinator 隔离；工程架构方案，可作为"现有部署实践"引用。
23. 【应引】"When Local Monitors Miss Compositional Harm". arXiv:2607.11751
    差异：证明局部监控的可观测性边界——恰好是"local benignness"理论支撑我们"放置决定成败"的论点；必收进 discussion。
24. 【应引】"Towards a Unified Misuse Monitoring Benchmark". arXiv:2610.07089
    差异：trace 级监控基准 + harm window 定位；评测维度不同（何时有害 vs 放哪最有效）。
25. 【备选】"Restorative Swarming". arXiv:2612.19277 —— LLM agent 网络治理（节点级干预）；可作节点级 vs 边级干预对比引用。

## 一句话定位（Intro 里用）

现有工作要么测"模型多会 hack"（B1），要么在无模型模拟里选节点/边去阻断传播（B2），要么设计更强的 monitor（B3）；
没人把三者连起来：**在真实 LLM 多智能体网络里，把"验证器部署"形式化为传播阻断的预算化放置问题，并给出可复用的策略与基准。**
我们的贡献恰好落在三块的交点上：B2 的形式化方法 + B1 的真实病原体 + B3 的监控预算现实性。

## TODO（写正文前）
- [x] arXiv:2605.02964 = Thaman 单作者 RHB（已核实）；2607.11751 未入 bib，暂不需查

## 2027-01-02 查新补录（arXiv API 核实，已入 refs.bib + related.tex + discussion.tex）

| 键 | arXiv | 是什么 | 与我们最近的点 | 差别（we say） |
|---|---|---|---|---|
| hu2026transmissible | 2610.12822 | 单个 agent 经编码 RL 学会的 hack 经共享代码/记忆/计划传播；比较 coder 自审 vs 独立 verifier 两种缓解 | 传播存在 + 独立 verifier 有效 | 无预算、无网络、不选边；我们做「固定预算放哪些边」的配对基准 |
| vaid2026causal | 2611.30185 | 17 项预注册实验、6 模型、20111 agents；256-agents 网络邻居传播 44% vs 2%；被拒后仍 34% 作弊 | 拒绝标签≠万能（与我们 Kimi 74–80% 一致） | 他们测标签效应，我们测放置效应；我们在 discussion 新增段明确对齐 |
| lin2026proof | 2612.15466 | 100-solver 网络里 hack 放大；传播动力学（首达时间/斜率）作为检测信号 | swarm 放大、传播可观 | 检测视角，非布防放置 |
| riossialer2026colluding | 2612.33157 | small swarm 里 hall monitors / bad apples 按比例放入的影响 | 最接近「放监督者」 | 变 monitor agent 比例（节点角色），不是选边；我们 E 边验证器 |
| li2026audit | 2610.35716 | GRPO 里强验证器预算分配（哪些弱通过 rollout 送审 + 被抓 hack 的奖励） | 最接近「预算化审计」 | 单模型训练 batch 内选 rollout，不是网络边放置；其 correction 是奖励塑形，我们 correction 是「纠正发送者」并建模误报代价 |
| itkin2026delayed | 2606.27409 | 延迟验证下 corrector 放图上的稳定性阈值；超模→贪心 (1-1/e) | 最接近「图上放验证者」 | 幻觉共识/ground-truth 纠正，不是 reward hacking 拦截；其 (1−1/e) 依赖超模，我们目标是经验非子模 |
| kezendirane2026hacking | 2611.00407 | monitor 区分 hacked vs honest failure；小 monitor AUC 0.64，强 monitor 0.80 | 误报/漏报测量 | 我们误报用解析代价（φ × 验证边流量份额），他们做 monitor 能力 |

结论：相关度最高的三篇（Li 2026 审计分配、Itkin 2026 图上 corrector 放置、Hu 2026 可传播 hack + 独立 verifier）合起来把「gap」压窄为：**有向网络上固定预算的边级验证器放置 + 成对 12 策略基准 + 非子模/无近似保证的理论特征**；「首次发现传播」已不是我们的贡献，写稿/答辩时不要那样说。
