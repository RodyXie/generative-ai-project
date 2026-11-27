# 从 midway 到 final：已经过时、要改的说法

行号对应 `midway 2/main.tex`。

## 一定要改，否则和实际做的不一致

| 行 | midway 原话（大意） | 实际情况 / final 怎么写 |
|---|---|---|
| 23, 81, 155 | "The generator evaluated so far is unfine-tuned Qwen2.5-7B-Instruct" | 现在冻结的是 **QLoRA 生成器**：r=16、alpha=32、557 步，在 train 上用 full4k 输入加 extractive/abstractive 题的人工证据训练。未微调的结果保留为对照。 |
| 71 | "the temperature is chosen from {0.1, 0.3, 1} on the training pilot" | 100 题的 pilot 作废了。τ 是全量打分**之后**，按只用训练集的 KL(human ‖ utility) 规则补选的（选出 0.3），三个温度都在 dev 上报告。要明说"事后补做、用到了人工标签做校准"。**主结果用哪个 τ 等 Lanfang 和 Rody 定。** |
| 71 | "with no development-based model selection" | 如果主结果用 τ=0.3，这句可以保留；如果改成 τ=0.1（按 dev 证据 F1 选的），这句必须删掉或改写。 |
| 115 | "If the gap remains for the utility selector, we will add OCR text of table images to the pool" | **不做 OCR。** 写清楚：差距还在（召回率 38–40 对 52），但全文 16k 在图表题上也下降，瓶颈是候选池里只有标题；OCR 需要重建候选池并重跑所有 selector 和 QLoRA。放进 Limitations / Future work。 |
| 117, 160 | "Rody Xie has already scored utility for 100 training questions…"，"ran the 100-question utility pilot" | 改成：在 A100 上用 BF16、QLoRA 生成器给全部 2,172 道训练题打分。 |
| 160 | "By November 23 the team will confirm…"，"Yudi Guo decides on table OCR…by November 27" 等整段计划 | 整段改写成实际分工和完成情况（final 的 Plan, Human Work & AI Use）。 |
| 65, 69 | "The 4k prefix…not yet run"，"A 4,096-token prefix is implemented but not yet run" | 4k 已经跑完，并且是 RQ1 的核心结果。 |
| 121, 139 | Table 3 / Table 4 是 "Skeleton…after the November 20 deadline" | 换成真实结果表。 |
| 155 | "The empty k=1 and k=5 rows…" | k=1/5 的证据指标已有（`outputs/analysis/selectors_k{1,5}.json`）；Answer-F1 要看 Lanfang 有没有跑。 |
| 165 | 算力只有 4 次 A10G dev 运行 | 要加上：QLoRA 训练（Lanfang）、A100 BF16 utility 打分和三个温度的 selector 训练（Rody）、Mac 上的 human selector 训练（1.68 h）。 |

## 新增内容（midway 里没有）

- **RQ1：** 按证据位置、4k 有没有截掉证据分组，配图 `outputs/figures/fig_rq1_position.pdf`，结论见 `outputs/analysis/RQ1_分析.md`。
- **Human vs. Utility：** 选段重合度、分组对比、温度敏感性，配图 `outputs/figures/fig_selectors.pdf`，结论见 `outputs/analysis/selectors_分析.md`。
- **训练标签对比：** 见 `outputs/analysis/utility_labels_分析.md`。
- **Limitations 要加的三点：**
  1. QLoRA 在同一批训练题上配人工证据训练过，utility 标签可能因此偏向人工证据；
  2. 只给 3 段时，无法回答的题表现很差（QLoRA 下 human 37.48，full16k 58.21）；
  3. 每个温度只训练了一个 seed。
- **RQ3 人工分析：** 用 `code/make_rq3_sheet.py` 生成标注表，结果写成分歧原因的分类统计。
