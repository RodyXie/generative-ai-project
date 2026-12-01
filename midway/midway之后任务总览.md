# C 的项目总览

**当前状态（2026-12-01）**
- **held-out test 已完成（12-01，只运行一次，全部核对通过）**：utility τ=0.1 − human = **+1.60 [+0.57, +2.62]**，按冻结规则判读为"utility 更好"（需注明 τ 是在 dev 上选出的、只有一个 seed）。full16k 57.95 最高，human 54.00，full4k 54.04，BM25 41.75。详见 [`09_test结果`](C_交付_2026-11-27/09_test结果_2026-12-01.md)、[`01` 表 0](C_交付_2026-11-27/01_三张汇报表.md)。AWS 已停机。下面 11-28 的状态保留作记录。

**11-28 时的状态**
- **dev 全部完成**：三档 utility 的 dev Answer F1 为 τ=0.1 46.63、τ=0.3 45.53、τ=1.0 44.79，都已独立复核（1,005 题，冻结身份一致，官方评分复算一致）。
- **最终 utility 版本拟定为 τ=0.1**：按 dev Answer F1 选出，需要 A、B 确认；human 与 τ=0.1 的最终比较以冻结后的一次 test 为准。
- **test 准备**：C 的代码已支持 `--split test --final-test`，并在 AWS 上验证过 dev 结果不受影响。A 的 test 候选段和 human 排名、B 的 τ=0.1 和 BM25 排名**都还没开始**。test 还没有运行，test 数据也没有打开过。
- AWS 实例已停机。

你负责让同一个 Qwen 读取不同证据、生成答案，再用官方脚本评分。A 提供人工监督的选段器和分组分析，B 提供 BM25、utility 选段器和三套温度排名。

## 写汇报时打开哪些文件

- **全部表格（唯一的数字来源）**：[三张汇报表](C_交付_2026-11-27/01_三张汇报表.md)。包括主结果（含三档 τ）、4k 截断和证据位置分组、793 题 oracle 同题比较，另附未微调对照和 k 表。每张表都写明生成器、题数、指标和来源，数字都已从逐题文件复算。下文只引用关键值。
- **代码与结论审查**：03 审查报告（本地材料），列出了哪些写法会误导、代码层面的解读限制，以及 test 之后各项结论怎么下。
- **test 计划**：04 test 可行性评估（本地材料）。
- **实验设置**：Qwen2.5-7B-Instruct，在 4,450 条构造的训练样本上做了 QLoRA，训练上下文只有 full4k 和人工证据两种。所有微调条件用同一个适配器，bfloat16，贪心生成，最多 128 个输出 token。选段条件只看选中的段落：正文按原文顺序，**图表标题放在正文之后**，不给论文标题和摘要；全文条件会额外看到标题和摘要。训练和推理配置见 [QLoRA 记录](QLORA_INSTRUCTION.md)，模型与训练清单见 [已上传的适配器](https://github.com/RodyXie/generative-ai-project/tree/ed9d56dcd7/outputs/c/qlora-train-3)。
- **主表**（Answer F1，百分制，同一组 1,005 道 dev 题）：
  - question-only 16.08
  - full4k 44.60
  - full16k 48.25
  - BM25 37.96
  - human 46.28
  - utility：τ=0.1 46.63 / τ=0.3 45.53 / τ=1.0 44.79

  后三种方法每题选三段。[六条件 CSV](../outputs/c/qlora-dev/qlora_dev_with_utility.csv) · [逐题答案与评分](../outputs/c/qlora-dev) · [两个新增温度](../outputs/c/utility-temperatures)
- **未微调对照**：question-only 13.98，full4k 41.32，full16k 43.28，BM25 31.73，human 40.05。不加载适配器，不要与微调结果直接相减。[原四条件 CSV](../reports/baseline_dev.csv) · [full4k 补充评分](../outputs/c/full4k-unfine-tuned/metrics_full4k_dev.json)。逐题文件只在 GitHub `lanf:outputs/c/full-dev/`。

## 三个研究问题分别讲什么

### RQ1 · 什么时候选三段比读全文有用？

同一微调模型下，human 在全体题上比 full4k 高 1.69 分，区间包含 0。这个总体差值掩盖了两个方向相反的效应：
- **4k 截掉了标注证据的 226 题**：human 高 15.30 分 [10.60, 20.12]。这组题多是长论文、证据靠后的题，有选择偏差，15.30 应理解为"4k 前缀在这些题上的损失"。
- **证据完整的 675 题**：差值只有 0.82 分，不显著。
- **证据完整在 16k 内的 897 题**：full16k − human 为 −0.22，选三段与全文打平。
- **没有可用标注证据的 104 题**（多为不可回答）：选三段明显不如全文，human 37.48，full4k 59.79。原因之一是生成器训练时从没见过"三段证据 + 不可回答"的样本。

三档 utility 的分组结果规律相同，见表 2。[A 的分组与置信区间](https://github.com/RodyXie/generative-ai-project/blob/abb645569d/outputs/analysis/RQ1_分析.md)

**老师问为什么选三段。**
- 训练集中，2,308 条带非空证据的可回答标注里，有 2,090 条最多引用三项（90.6%）。
- 未微调模型下的 k=1、3、5：human 依次为 35.93、40.05、40.40；BM25 为 25.30、31.73、35.10。human − BM25 的差距从 10.63 缩小到 5.30。
- utility 在 k=1/5 下只有证据指标，没有 Answer F1。

**proposal 另列的"相同证据 token 预算"**：没有做到。平均证据长度为 BM25 399、human 415、utility 447–457 个 token，三档 utility 都比 human 多 8–10%。11-30 已用 dev 数据检验（`01` 表 4a）：τ=0.1 在证据比 human 长的 382 题上与 human 持平（0.00），逐题 token 差与答案分差几乎不相关（Spearman −0.02），τ=1.0 无论证据长短都落后约 2.5 分。**长度不是差异的来源**，不需要另做等长实验，局限里如实写明预算没有对齐即可。[k 实验与配对区间](../outputs/c/k-unfine-tuned) · 原设计（本地材料）

### RQ2 · 人工监督和模型 utility 监督，哪一种让 Qwen 答得更好？

human 是用人工标注训练出的选段器。utility 是用"加入某段后，生成器给参考答案的概率提高多少"来训练的选段器，温度 τ 控制训练标签的集中程度。

**test 结论（12-01）**：utility τ=0.1 54.00 → 55.60，− human = +1.60 [+0.57, +2.62]，Evidence F1 37.44 对 38.76。按冻结规则判读为"utility 更好"。

**dev 上的结论随 τ 改变**（配对区间取自各目录的 `human_vs_utility.json`）：

| utility 版本 | Answer F1 | − human [区间] | Evidence F1 |
|---|---:|---|---:|
| τ=0.1（最终版本，按 dev Answer F1 选出） | 46.63 | +0.35 [−0.64, 1.35] | 33.53 |
| τ=0.3（训练集 KL 规则选出，规则是事后加入的） | 45.53 | −0.76 [−1.90, 0.37] | 32.65 |
| τ=1.0（原始实验） | 44.79 | −1.50 [−2.78, −0.24] | 31.95 |
| human | 46.28 | — | 35.33 |

- "human 优于 utility"只在 τ=1.0 下成立；τ≤0.3 时两者在 dev 上没有可区分的差异。τ=1.0 的差距主要来自训练标签过平。
- τ=0.1 比 τ=1.0 高 1.84 [0.67, 3.12]，比 τ=0.3 高 1.10 [0.30, 1.95]。dev 上的两个指标（Evidence F1 和 Answer F1）都指向 0.1。
- **选择 τ=0.1 的写法**：团队比较了三档温度，按核心指标 dev Answer F1 选出 0.1。三档 dev 结果全部报告。midway 第 71 行"no development-based model selection"必须改写。
- **这个选法比 τ=0.3 的规则更贴合 RQ2**：τ=0.3 的规则用人工标注的分布来校准 utility，等于把人工监督掺进了 utility selector；按 Answer F1 选只看答案。
- **限制**：human selector 没有用 dev 选过任何东西，utility 却在 dev 上从三档里挑了最好的一档，所以 τ=0.1 在 dev 上的 +0.35 偏乐观，**不能当作结论**。每个温度只有一个 seed，区间不包括训练随机性。0.1 是候选范围的最低一档，最优值可能更低，但现在不再在 dev 上加档。
- 每段独立打 utility 分，无法测出两段合用时的互补或重复效果。**dev 检验**（`01` 表 4c）：在需要 2 段以上证据的 285 题上，τ=0.3 和 τ=1.0 显著落后 human（−2.0、−2.4），τ=0.1 的差距不显著（−0.50 [−2.35, 1.34]），说明独立打分有代价，但对最终版本影响有限。
- 去掉 36 道触顶题后，所有比较的方向不变（`01` 表 4b）；τ=1.0 下 human 的优势变成边缘显著（区间上端 +0.01）。
- 生成器在训练集上用人工证据微调过，utility 标签也用这个生成器打分，可能让 utility 向 human 靠拢；在这种偏向下 τ=0.1 仍不输 human，所以"两者相当"的结论是保守的。

[B 的校准依据](https://github.com/RodyXie/generative-ai-project/blob/700a8ada2a/outputs/analysis/utility_temperature_train/README.md) · [三组排名和证据分数](https://github.com/RodyXie/generative-ai-project/tree/700a8ada2a/outputs/selectors/utility_temperatures)

**直接给标注证据的对照（human oracle）**：题集是 793 道"第一条合格参考为抽取式或生成式"的题。微调 Qwen 直接读标注证据得 53.29；同一批题上 human 得 43.15，utility 依次为 43.43（τ=0.1）、42.44（τ=0.3）、41.61（τ=1.0）。oracle 比任何 selector 都高约 10 分，远大于 human 与 utility 之间的差距，**主要瓶颈在"选对证据"**。代码里另有一套更严格的 746 题配置，53.29 对应的是 793 题清单。proposal 中另列的 utility oracle 是否交付，仍待团队明确。[oracle 结果](../outputs/c/oracle-adapted-dev) · [实际题单](../outputs/c/oracle-first-eligible-dev-ids.json)

### RQ3 · 两个选段器在哪里分歧，换段后答案发生了什么？

**比较对象改为 human vs utility τ=0.1。** 两者总分几乎相同，问题变成：两边各在哪些题上选到了更有用的证据。

**A 的发现**：k=3 时，utility 与 human 平均重合 2.27 段（τ=1.0）到 2.40 段（τ=0.1）。在只有正文证据的题上两者打平；在引用图表的 164 题上，utility 很少选图表标题，Evidence F1 比 human 低 7.5，但 Answer F1 只低 1.1（τ=0.1：33.54 vs 34.68）。这说明图表标题本身对答题帮助不大。

**C 已准备的题包**：
- A 的选段记录与 C 的逐题答案已按 question_id 全部对齐，候选表里已经有三档 τ 的答案和分数。
- τ=0.1 下与 human 重合 ≤1 段的有 74 题：39 题答案得分不变，19 题 human 更好，16 题 utility 更好，28 题引用了图表。（之前报的 30/23/21 是小数位数不一致造成的误差，已更正。）
- **74 题卡片已按 τ=0.1 生成**：`C_交付_2026-11-27/rq3/sheet_tau0p1_n74/`，按 Yudi 25 / Rody 25 / Lanfang 24 分配。
- 给 B 画散点图的数据已包含 human、BM25 和三档 utility。是否发给 B 由 Lanfang 决定。

**需要三人确定**：题单（卡片已按 74 题全量生成；如果想减少工作量，可以从中分层抽 50 题）、题数和分工（原计划每人约 17 题）、是否增加"哪一段导致答案变化"一列。两边答案相同或无法判断原因的题照实记录。已有的 24 例是 baseline 输出审阅，另计。[题包与待定规则](C_交付_2026-11-27/02_RQ3标注题包与待定规则.md) · [A 的分析和逐题文件](https://github.com/RodyXie/generative-ai-project/tree/abb645569d/outputs/analysis) · 分工表（本地材料） · [已有 24 例材料](../reports/C_24_CASE_REVIEW.md)

## C 接下来实际要交什么

1. **现在能写**：起草 Generator & Experimental Setup、Baselines & Evaluation Metrics、Results & Figures。表格直接用[三张汇报表](C_交付_2026-11-27/01_三张汇报表.md)。方法部分要写明：
   - 拼接顺序（正文按原文顺序，图表标题在后）；
   - 全文条件多看了标题和摘要；
   - 证据 token 没有对齐；
   - 每个温度只有一个 seed，区间只反映题目抽样；
   - 题型 F1 用固定题型口径；
   - τ=0.1 是按 dev Answer F1 选出的。

   midway 稿中已过时的说法，见 A 的 [从midway到final要改的地方](https://github.com/RodyXie/generative-ai-project/blob/abb645569d/从midway到final要改的地方.md)。
2. **test：✅ 已完成（11-30 冻结，12-01 运行并核对）**。结果见 [09 test 结果](C_交付_2026-11-27/09_test结果_2026-12-01.md)。剩下的是把它写进终稿：RQ2 写成"utility 更好（+1.6，单 seed，τ 在 dev 上选出）"，RQ1 写明 test 上 full16k 仍最高。
3. **现在能与 A/B 做**：确认 RQ3 题单（74 题卡片已生成），完成分到的约 24 题，把散点数据交给画图的人。OCR 方面，A 建议不做（候选池里只有图表标题，要加就得重建候选池并重跑所有 selector 和 QLoRA），改写进 Limitations，等团队确认。
4. **团队决定**：A、B 确认 τ=0.1 为最终 utility 版本；共享 token 预算、utility oracle、746 题子集是否纳入终稿。
5. **最后**：合并代码、图表、人工案例和 Human Work & AI Use 说明。注意：24 例触顶审阅（`reports/C_24_CASE_REVIEW.md`）的核查者是 Codex 助手，Lanfang 的人工复核还没做。写 Human Work & AI Use 时要如实说明，或者先完成人工复核。

查旧稿用 midway PDF（本地材料），查评分口径用 [baseline 报告](../reports/C_BASELINE_RESULTS.md)，查实现用 [生成与评测代码](../code)，在 Finder 浏览实物用 C 的材料入口（本地材料），接手步骤见 [执行手册（团队 test 交接）](C_交付_2026-11-27/06_test交接_A_B.md)。
