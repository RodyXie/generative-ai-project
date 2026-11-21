# 给 Rody：生成器已经冻结，可以开始全量 utility

生成器不再微调。就用现在这版未微调的 Qwen2.5-7B-Instruct。

- 模型：`Qwen/Qwen2.5-7B-Instruct`
- revision：`a09a35458c702b33eeacc393d103063234e8bc28`
- 精度：bfloat16
- 提示词：`c-draft-v1`，调用 `c_prompt.messages_for`
- 不要加载适配器。你现在的 `score_utility.py` 只加载基座，这正是要的模型

100 题 pilot 用的就是这个模型和这份提示词，所以那些分数不用作废。它们仍然只是训练题上的打分检查，不是 development 的 Answer-F1。全量请用新的输出路径，不要覆盖 pilot 的文件。

## 请现在做

用这个冻结模型给全部合格训练题打 utility，再训练 utility selector，交出 development 的选择文件 `selections_utility_dev.jsonl`。

不需要训练集 BM25。评测继续用你已经交过的 `selections_bm25_dev.jsonl`。

## 不要做

- 不要改提示词。
- 不要改模型或 revision。
- 不要等适配器。没有适配器。
