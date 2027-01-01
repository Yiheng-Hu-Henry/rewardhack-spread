% related_work_notes.md --- Related Work 候选清单 + 差异短评（A3 交付）
% 三块：B1 LLM reward hacking / B2 传播与放置（IM、谣言阻断）/ B3 多智能体监控与控制
% 标注：【必引】= 论文必须出现；【应引】= 强烈建议；【备选】= 写作时再定。
% arXiv 号以 2027-01 检索为准；写正文前抽查 2-3 个（见文末 TODO）。

## B1 LLM reward hacking / specification gaming

1. 【必引】Skalse et al. 2022, "Defining and Characterizing Reward Hacking", NeurIPS. arXiv:2209.13085
   差异：给出 reward hacking 的形式化定义与不可检测性结果；我们定义的是"网络中未验证 agent-round 被黑率"这一可度量对象，不改其定义。
2. 【必引】Gao et al. 2023, "Scaling Laws for Reward Model Overoptimization", ICML. arXiv:2210.10760
   差异：训练时 RM 过优化；我们研究部署后 agent 网络中 hacking 的传播与验证预算的放置。
3. 【必引】Baker et al. 2025 (OpenAI, coding-RL reward hacking, [TODO: 核对 arXiv 号，约 2506.])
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
- [ ] 核对 Baker et al. 2025 的准确 arXiv 号与题目
- [ ] 核对 Nguyen et al. 2012 的 venue（WSDM？）与标题
- [ ] 核对 He et al. 2012 与 NeurIPS 2017 多 cascade 论文的作者归属
- [ ] 抽查 arXiv:2605.02964、2607.11751 的题目/作者（转 bib 时）
- [ ] sk-9d88 后台跑完 N=8 6 种子 + Qwen 后，Related Work 里 "real-LLM evidence" 段落同步更新
