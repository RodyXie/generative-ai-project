# RQ3 · 开发集证据分歧标注

在 1,005 道开发题上比较 human 和 utility（τ=0.1）的 top-3。两者最多共享一段的题共 74 道，全部进入标注。8 道没有共同段落，66 道共享一段。39 道的 Answer F1 持平，19 道 human 较高，16 道 utility 较高。

- [标注卡片](sheet_tau0p1_n74/rq3_sheet.html)与[空白标注表](sheet_tau0p1_n74/rq3_labels.csv)使用相同题号。Yudi、Rody、Lanfang 分别负责 25、25、24 题，无共同标注题。
- [Rody 已完成的 25 题](https://github.com/RodyXie/generative-ai-project/blob/dbc4d0ccde3018169224c3c5a4ba5ef3a51bd934/outputs/analysis/rq3/rq3_rody_final.csv)
- [逐题候选表](rq3_candidate_pool_k3.csv)、[各方法逐题得分](scatter_evidence_vs_answer_k3.csv)、[对齐检查](rq3_alignment_summary.json)、[生成脚本](../../scripts/build_rq3.py)

## 分类规则草案（供讨论）

1. 先读问题和全部参考答案，再看两边 top-3，最后看两份答案和分数。
2. `sufficient`：只根据给出的三段能否答对题。答案正确但所需信息不在三段里（模型靠先验答对）时记 neither，并在 notes 里说明。
3. `reason` 取最主要的一个：
   - **caption-or-table**：需要表格或图中的数字，候选池里只有标题；
   - **missing-context**：一边漏掉了关键定义或设置段；
   - **redundant**：一边三段内容重复，挤掉了互补证据。这一类对应老师关于"独立打分忽略互补"的问题，要特别记录；
   - **gold-incomplete**：非 gold 段同样足以回答，说明人工证据标注不全；
   - **distractor**：一边选中了相关但误导的段；
   - **unanswerable**：题目本身不可回答，两边差别来自模型是否拒答；
   - **other**。
4. 两份答案相同、或看不出原因的题照实记录，不要硬归类。
